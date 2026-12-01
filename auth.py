
"""Модуль регистрации и авторизации LangAce."""

import os
import time
import secrets
import hashlib
import hmac

from io import BytesIO
from PIL import Image, ImageOps, UnidentifiedImageError

from pathlib import Path
from dotenv import load_dotenv

from contextlib import closing

from database import get_connection, is_postgres
from config import get_setting

from argon2 import PasswordHasher
from argon2.exceptions import (
    VerificationError,
    InvalidHashError
)

from email_validator import validate_email, EmailNotValidError

from mailer import send_code_email

# Объект для безопасного хеширования паролей.
password_hasher = PasswordHasher()

# Ограничения длины пароля.
MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 128

# Загружаем конфиденциальные настройки.
load_dotenv(
    Path(__file__).resolve().parent / ".env"
)

# Настройки кодов подтверждения.
CODE_LENGTH = 6

CODE_TTL = 600

MAX_CODE_ATTEMPTS = 5

RESEND_INTERVAL = 60

# Настройки защиты от перебора паролей.
MAX_LOGIN_ATTEMPTS = 5

LOGIN_LOCK_TIME = 300

# Вспомогательный хеш для проверки
# несуществующих аккаунтов.
DUMMY_PASSWORD_HASH = password_hasher.hash(
    secrets.token_urlsafe(32)
)

def init_auth_db():
    """Создание таблиц для системы авторизации."""

    user_id_type = "BIGINT" if is_postgres() else "INTEGER"
    blob_type = "BYTEA" if is_postgres() else "BLOB"

    with closing(get_connection()) as connection:
        with connection:
            # Таблица учётных записей. Email заранее приводится к нижнему регистру,
            # поэтому обычного UNIQUE достаточно и для SQLite, и для PostgreSQL.
            connection.execute(f"""
                CREATE TABLE IF NOT EXISTS accounts (
                    user_id {user_id_type} PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    email_verified INTEGER NOT NULL DEFAULT 0
                        CHECK (email_verified IN (0, 1)),
                    failed_attempts INTEGER NOT NULL DEFAULT 0,
                    locked_until INTEGER NOT NULL DEFAULT 0,
                    session_version INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY (user_id)
                        REFERENCES users(id) ON DELETE CASCADE
                )
            """)

            connection.execute(f"""
                CREATE TABLE IF NOT EXISTS profile_avatars (
                    user_id {user_id_type} PRIMARY KEY,
                    image_data {blob_type} NOT NULL,
                    FOREIGN KEY (user_id)
                        REFERENCES accounts(user_id) ON DELETE CASCADE
                )
            """)

            connection.execute(f"""
                CREATE TABLE IF NOT EXISTS profile_settings (
                    user_id {user_id_type} PRIMARY KEY,
                    theme TEXT NOT NULL DEFAULT 'light'
                        CHECK (theme IN ('light', 'dark')),
                    FOREIGN KEY (user_id)
                        REFERENCES accounts(user_id) ON DELETE CASCADE
                )
            """)

            # Совместимость с более ранней версией локальной базы.
            if is_postgres():
                columns = connection.execute("""
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = current_schema()
                      AND table_name = 'accounts'
                """).fetchall()
                column_names = {column[0] for column in columns}
            else:
                columns = connection.execute(
                    "PRAGMA table_info(accounts)"
                ).fetchall()
                column_names = {column[1] for column in columns}

            if "session_version" not in column_names:
                connection.execute("""
                    ALTER TABLE accounts
                    ADD COLUMN session_version INTEGER NOT NULL DEFAULT 1
                """)

            connection.execute(f"""
                CREATE TABLE IF NOT EXISTS auth_codes (
                    user_id {user_id_type} NOT NULL,
                    purpose TEXT NOT NULL
                        CHECK (purpose IN (
                            'email_verification',
                            'password_reset'
                        )),
                    code_hash TEXT NOT NULL,
                    expires_at INTEGER NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    sent_at INTEGER NOT NULL,
                    PRIMARY KEY (user_id, purpose),
                    FOREIGN KEY (user_id)
                        REFERENCES accounts(user_id) ON DELETE CASCADE
                )
            """)


# ========================================
# ПРОВЕРКА РЕГИСТРАЦИОННЫХ ДАННЫХ
# ========================================

def normalize_email(email):
    """Проверка и нормализация электронной почты."""

    try:

        result = validate_email(
            email.strip(),
            check_deliverability=False
        )

        return result.normalized.lower()

    except EmailNotValidError as error:

        raise ValueError(
            "Введите корректный адрес электронной почты."
        ) from error


def validate_password(password):
    """Проверка требований к паролю."""

    if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:

        raise ValueError(
            f"Пароль должен содержать от "
            f"{MIN_PASSWORD_LENGTH} до "
            f"{MAX_PASSWORD_LENGTH} символов."
        )


# ========================================
# РЕГИСТРАЦИЯ ПОЛЬЗОВАТЕЛЯ
# ========================================

def register_account(name, email, password):
    """Создание нового пользовательского аккаунта."""

    # Убираем лишние пробелы из имени.
    name = name.strip()

    # Проверяем длину имени.
    if not 2 <= len(name) <= 50:

        raise ValueError(
            "Имя должно содержать от 2 до 50 символов."
        )

    # Проверяем электронную почту.
    email = normalize_email(email)

    # Проверяем пароль.
    validate_password(password)

    # Создаём безопасный хеш пароля.
    # Сам пароль в базе данных не хранится.
    password_hash = password_hasher.hash(password)

    with closing(get_connection()) as connection:

        with connection:

            # Начинаем транзакцию записи.
            connection.execute("BEGIN")

            # Проверяем, зарегистрирована ли почта.
            existing_account = connection.execute("""
                SELECT user_id
                FROM accounts
                WHERE email = ?
            """, (email,)).fetchone()

            if existing_account is not None:

                raise ValueError(
                    "Не удалось создать аккаунт. "
                    "Проверьте данные или воспользуйтесь входом."
                )

            # Создаём новый пользовательский профиль.
            cursor = connection.execute("""
                INSERT INTO users (name)
                VALUES (?)
                RETURNING id
            """, (name,))

            # Получаем уникальный ID пользователя.
            user_id = cursor.fetchone()[0]

            # Создаём связанную учётную запись.
            connection.execute("""
                INSERT INTO accounts (
                    user_id,
                    email,
                    password_hash,
                    email_verified
                )
                VALUES (?, ?, ?, 0)
            """, (
                user_id,
                email,
                password_hash
            ))

    # Возвращаем идентификатор нового пользователя.
    return user_id


# ========================================
# ЗАЩИТА КОДОВ ПОДТВЕРЖДЕНИЯ
# ========================================

def hash_code(user_id, purpose, code):
    """Создание защищённого хеша временного кода."""

    # Получаем секретный ключ из окружения.
    secret_key = get_setting("AUTH_SECRET_KEY")

    if not secret_key or len(secret_key) < 64:

        raise RuntimeError(
            "Не настроен секретный ключ авторизации."
        )

    # Привязываем код к конкретному пользователю
    # и назначению операции.
    message = f"{user_id}:{purpose}:{code}"

    # Создаём HMAC на основе SHA-256.
    return hmac.new(
        secret_key.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()


# ========================================
# ГЕНЕРАЦИЯ КОДА ПОДТВЕРЖДЕНИЯ
# ========================================

def create_verification_code(user_id):
    """Создание шестизначного кода подтверждения почты."""

    current_time = int(time.time())

    # Генерируем криптографически стойкий код.
    # Начальные нули сохраняются.
    code = str(
        secrets.randbelow(10 ** CODE_LENGTH)
    ).zfill(CODE_LENGTH)

    code_hash = hash_code(
        user_id,
        "email_verification",
        code
    )

    with closing(get_connection()) as connection:

        with connection:

            connection.execute("BEGIN")

            # Проверяем существование аккаунта.
            account = connection.execute("""
                SELECT email_verified
                FROM accounts
                WHERE user_id = ?
            """, (user_id,)).fetchone()

            if account is None:

                raise ValueError("Аккаунт не найден.")

            if account[0] == 1:

                raise ValueError(
                    "Электронная почта уже подтверждена."
                )

            # Проверяем время предыдущей отправки.
            previous_code = connection.execute("""
                SELECT sent_at
                FROM auth_codes
                WHERE user_id = ?
                AND purpose = ?
            """, (
                user_id,
                "email_verification"
            )).fetchone()

            if previous_code is not None:

                elapsed = current_time - previous_code[0]

                if elapsed < RESEND_INTERVAL:

                    remaining = RESEND_INTERVAL - elapsed

                    raise ValueError(
                        f"Повторная отправка доступна "
                        f"через {remaining} сек."
                    )

            # Сохраняем новый код вместо предыдущего.
            connection.execute("""
                INSERT INTO auth_codes (
                    user_id,
                    purpose,
                    code_hash,
                    expires_at,
                    attempts,
                    sent_at
                )
                VALUES (?, ?, ?, ?, 0, ?)

                ON CONFLICT(user_id, purpose)
                DO UPDATE SET
                    code_hash = excluded.code_hash,
                    expires_at = excluded.expires_at,
                    attempts = 0,
                    sent_at = excluded.sent_at
            """, (
                user_id,
                "email_verification",
                code_hash,
                current_time + CODE_TTL,
                current_time
            ))

    # Исходный код передаётся модулю отправки писем.
    # В открытом виде в базе он не хранится.
    return code


# ========================================
# ПОДТВЕРЖДЕНИЕ ЭЛЕКТРОННОЙ ПОЧТЫ
# ========================================

def verify_email_code(user_id, code):
    """Проверка кода и подтверждение аккаунта."""

    code = code.strip()

    # Проверяем формат введённого кода.
    if (
        len(code) != CODE_LENGTH
        or not code.isascii()
        or not code.isdigit()
    ):

        return False

    with closing(get_connection()) as connection:

        with connection:

            connection.execute("BEGIN")

            # Получаем сохранённые параметры кода.
            record = connection.execute("""
                SELECT
                    code_hash,
                    expires_at,
                    attempts
                FROM auth_codes
                WHERE user_id = ?
                AND purpose = ?
            """, (
                user_id,
                "email_verification"
            )).fetchone()

            if record is None:

                return False

            saved_hash, expires_at, attempts = record

            # Проверяем срок действия.
            if int(time.time()) >= expires_at:

                return False

            # Проверяем количество попыток.
            if attempts >= MAX_CODE_ATTEMPTS:

                return False

            # Вычисляем хеш введённого кода.
            entered_hash = hash_code(
                user_id,
                "email_verification",
                code
            )

            # Безопасно сравниваем хеши.
            if not hmac.compare_digest(
                saved_hash,
                entered_hash
            ):

                # Увеличиваем счётчик неверных попыток.
                connection.execute("""
                    UPDATE auth_codes
                    SET attempts = attempts + 1
                    WHERE user_id = ?
                    AND purpose = ?
                """, (
                    user_id,
                    "email_verification"
                ))

                return False

            # Подтверждаем электронную почту.
            connection.execute("""
                UPDATE accounts
                SET email_verified = 1
                WHERE user_id = ?
            """, (user_id,))

            # Удаляем использованный код.
            connection.execute("""
                DELETE FROM auth_codes
                WHERE user_id = ?
                AND purpose = ?
            """, (
                user_id,
                "email_verification"
            ))

    return True

def request_verification_email(user_id):
    """Создание и отправка кода подтверждения."""

    # Получаем адрес из базы данных,
    # а не из произвольного пользовательского ввода.
    with closing(get_connection(read_only=True)) as connection:

        account = connection.execute("""
            SELECT email
            FROM accounts
            WHERE user_id = ?
        """, (user_id,)).fetchone()

    if account is None:

        raise ValueError("Аккаунт не найден.")

    # Генерируем защищённый временный код.
    code = create_verification_code(user_id)

    # Отправляем код на почту пользователя.
    send_code_email(
        email=account[0],
        code=code,
        purpose="email_verification"
    )


# ========================================
# АВТОРИЗАЦИЯ ПОЛЬЗОВАТЕЛЯ
# ========================================

def authenticate_account(email, password):
    """Проверка данных для входа в аккаунт."""

    # Проверяем формат электронной почты.
    try:

        email = normalize_email(email)

    except ValueError:

        return None

    # Ограничиваем максимальную длину пароля.
    if len(password) > MAX_PASSWORD_LENGTH:

        return None

    with closing(get_connection()) as connection:

        with connection:

            # Начало транзакции проверки учётных данных
            # и обновления состояния авторизации.
            connection.execute("BEGIN")

            current_time = int(time.time())

            # Получаем сведения об аккаунте.
            account = connection.execute("""
                SELECT
                    accounts.user_id,
                    users.name,
                    accounts.email,
                    accounts.password_hash,
                    accounts.email_verified,
                    accounts.failed_attempts,
                    accounts.locked_until,
                    accounts.session_version

                FROM accounts

                JOIN users
                    ON users.id = accounts.user_id

                WHERE accounts.email = ?
            """, (email,)).fetchone()

            # Если аккаунта нет, выполняем
            # вспомогательную проверку пароля.
            if account is None:

                try:

                    password_hasher.verify(
                        DUMMY_PASSWORD_HASH,
                        password
                    )

                except (VerificationError, InvalidHashError):

                    pass

                return None

            # Распаковываем сведения об аккаунте.
            (
                user_id,
                name,
                saved_email,
                password_hash,
                email_verified,
                failed_attempts,
                locked_until,
                session_version
            ) = account

            # Проверяем временную блокировку.
            if current_time < locked_until:

                return None

            # Если срок блокировки закончился,
            # начинаем подсчёт попыток заново.
            if locked_until != 0:

                failed_attempts = 0

                locked_until = 0

            # Проверяем пароль с помощью Argon2id.
            try:

                password_correct = password_hasher.verify(
                    password_hash,
                    password
                )

            except (VerificationError, InvalidHashError):

                password_correct = False

            # Обрабатываем неверный пароль.
            if not password_correct:

                failed_attempts += 1

                # После пяти ошибок блокируем вход.
                if failed_attempts >= MAX_LOGIN_ATTEMPTS:

                    locked_until = (
                        current_time + LOGIN_LOCK_TIME
                    )

                # Сохраняем состояние защиты аккаунта.
                connection.execute("""
                    UPDATE accounts

                    SET failed_attempts = ?,
                        locked_until = ?

                    WHERE user_id = ?
                """, (
                    failed_attempts,
                    locked_until,
                    user_id
                ))

                return None

            # При правильном пароле сбрасываем
            # счётчик неудачных попыток.
            connection.execute("""
                UPDATE accounts

                SET failed_attempts = 0,
                    locked_until = 0

                WHERE user_id = ?
            """, (user_id,))

            # Проверяем подтверждение электронной почты.
            if not email_verified:

                return {
                    "status": "verification_required",
                    "user_id": user_id,
                    "email": saved_email
                }

            # Возвращаем сведения о пользователе
            # только после успешной проверки.
            return {
                "status": "success",
                "user_id": user_id,
                "name": name,
                "email": saved_email,
                "session_version": session_version
            }


# ========================================
# ВОССТАНОВЛЕНИЕ ПАРОЛЯ
# ========================================

def request_password_reset(email):
    """Создание и отправка кода восстановления пароля."""

    # Проверяем корректность электронной почты.
    try:

        email = normalize_email(email)

    except ValueError:

        return

    with closing(get_connection()) as connection:

        with connection:

            connection.execute("BEGIN")

            # Ищем аккаунт с подтверждённой почтой.
            account = connection.execute("""
                SELECT user_id, email
                FROM accounts
                WHERE email = ?
                AND email_verified = 1
            """, (email,)).fetchone()

            # Не раскрываем существование аккаунта.
            if account is None:

                return

            user_id, saved_email = account

            current_time = int(time.time())

            # Проверяем время предыдущего запроса.
            previous_code = connection.execute("""
                SELECT sent_at
                FROM auth_codes
                WHERE user_id = ?
                AND purpose = 'password_reset'
            """, (user_id,)).fetchone()

            # Ограничиваем частоту отправки писем.
            if previous_code is not None:

                elapsed = current_time - previous_code[0]

                if elapsed < RESEND_INTERVAL:

                    return

            # Генерируем шестизначный случайный код.
            code = str(
                secrets.randbelow(10 ** CODE_LENGTH)
            ).zfill(CODE_LENGTH)

            # Создаём защищённый хеш кода.
            code_hash = hash_code(
                user_id,
                "password_reset",
                code
            )

            # Сохраняем новый код в базе данных.
            connection.execute("""
                INSERT INTO auth_codes (
                    user_id,
                    purpose,
                    code_hash,
                    expires_at,
                    attempts,
                    sent_at
                )
                VALUES (?, 'password_reset', ?, ?, 0, ?)

                ON CONFLICT(user_id, purpose)
                DO UPDATE SET
                    code_hash = excluded.code_hash,
                    expires_at = excluded.expires_at,
                    attempts = 0,
                    sent_at = excluded.sent_at
            """, (
                user_id,
                code_hash,
                current_time + CODE_TTL,
                current_time
            ))

    # Отправляем письмо после сохранения кода.
    send_code_email(
        email=saved_email,
        code=code,
        purpose="password_reset"
    )


def reset_password(email, code, new_password):
    """Проверка кода и установка нового пароля."""

    # Проверяем требования к новому паролю.
    validate_password(new_password)

    # Проверяем адрес электронной почты.
    try:

        email = normalize_email(email)

    except ValueError:

        return False

    code = code.strip()

    # Проверяем формат кода.
    if (
        len(code) != CODE_LENGTH
        or not code.isascii()
        or not code.isdigit()
    ):

        return False

    with closing(get_connection()) as connection:

        with connection:

            connection.execute("BEGIN")

            # Получаем сведения об аккаунте.
            account = connection.execute("""
                SELECT user_id
                FROM accounts
                WHERE email = ?
                AND email_verified = 1
            """, (email,)).fetchone()

            if account is None:

                return False

            user_id = account[0]

            # Получаем сохранённый код восстановления.
            record = connection.execute("""
                SELECT
                    code_hash,
                    expires_at,
                    attempts
                FROM auth_codes
                WHERE user_id = ?
                AND purpose = 'password_reset'
            """, (user_id,)).fetchone()

            if record is None:

                return False

            saved_hash, expires_at, attempts = record

            # Проверяем срок действия кода.
            if int(time.time()) >= expires_at:

                return False

            # Проверяем количество попыток.
            if attempts >= MAX_CODE_ATTEMPTS:

                return False

            # Вычисляем хеш введённого кода.
            entered_hash = hash_code(
                user_id,
                "password_reset",
                code
            )

            # Сравниваем хеши.
            if not hmac.compare_digest(
                saved_hash,
                entered_hash
            ):

                # Учитываем неудачную попытку.
                connection.execute("""
                    UPDATE auth_codes
                    SET attempts = attempts + 1
                    WHERE user_id = ?
                    AND purpose = 'password_reset'
                """, (user_id,))

                return False

            # Хешируем новый пароль алгоритмом Argon2id.
            new_password_hash = password_hasher.hash(
                new_password
            )

            # Обновляем пароль и снимаем блокировку.
            connection.execute("""
                UPDATE accounts

                SET password_hash = ?,
                    failed_attempts = 0,
                    locked_until = 0,
                    session_version = session_version + 1

                WHERE user_id = ?
            """, (
                new_password_hash,
                user_id
            ))

            # Удаляем использованные временные коды.
            connection.execute("""
                DELETE FROM auth_codes
                WHERE user_id = ?
            """, (user_id,))

    return True



# ========================================
# ПРОВЕРКА ПОЛЬЗОВАТЕЛЬСКОГО СЕАНСА
# ========================================

def is_session_valid(user_id, session_version):
    """Проверка актуальности пользовательского сеанса."""

    with closing(get_connection(read_only=True)) as connection:

        # Получаем текущую версию сеанса из базы.
        account = connection.execute("""
            SELECT session_version, email_verified
            FROM accounts
            WHERE user_id = ?
        """, (user_id,)).fetchone()

    # Проверяем существование аккаунта.
    if account is None:

        return False

    saved_version, email_verified = account

    # Сеанс действителен только при совпадении версий
    # и наличии подтверждённой электронной почты.
    return (
        saved_version == session_version
        and email_verified == 1
    )


def load_session_profile(user_id, session_version):
    """Один запрос для проверки сеанса, темы, аватара и прогресса.

    Данные читаются заново при каждом полном запуске страницы и не
    попадают в глобальный кэш. Чужой или отозванный сеанс не получит профиль.
    """
    aggregate = ("string_agg(CAST(p.module_id AS TEXT), ',')" if is_postgres()
                 else "group_concat(p.module_id, ',')")
    with closing(get_connection(read_only=True)) as connection:
        row = connection.execute(f"""
            SELECT COALESCE(s.theme, 'light'), v.image_data,
                   (SELECT {aggregate} FROM progress p WHERE p.user_id = a.user_id)
            FROM accounts a
            LEFT JOIN profile_settings s ON s.user_id = a.user_id
            LEFT JOIN profile_avatars v ON v.user_id = a.user_id
            WHERE a.user_id = ? AND a.session_version = ? AND a.email_verified = 1
        """, (user_id, session_version)).fetchone()
    if row is None:
        return None
    return {"theme": row[0], "avatar": row[1],
            "completed": {int(value) for value in row[2].split(',')} if row[2] else set()}


# ========================================
# СМЕНА ПАРОЛЯ В ЛИЧНОМ КАБИНЕТЕ
# ========================================

def change_password(
    user_id,
    session_version,
    current_password,
    new_password
):
    """Изменение пароля авторизованного пользователя."""

    # Проверяем требования к новому паролю.
    validate_password(new_password)

    # Новый пароль должен отличаться от текущего.
    if current_password == new_password:

        raise ValueError(
            "Новый пароль должен отличаться от текущего."
        )

    if len(current_password) > MAX_PASSWORD_LENGTH:

        return False

    with closing(get_connection()) as connection:

        with connection:

            connection.execute("BEGIN")

            # Получаем сведения об аккаунте.
            account = connection.execute("""
                SELECT
                    password_hash,
                    email_verified,
                    session_version,
                    failed_attempts,
                    locked_until

                FROM accounts

                WHERE user_id = ?
            """, (user_id,)).fetchone()

            if account is None:

                return False

            (
                password_hash,
                email_verified,
                saved_version,
                failed_attempts,
                locked_until
            ) = account

            # Проверяем подтверждение почты
            # и актуальность текущего сеанса.
            if (
                email_verified != 1
                or saved_version != session_version
            ):

                return False

            current_time = int(time.time())

            # Проверяем временную блокировку.
            if current_time < locked_until:

                return False

            # Сбрасываем счётчик после окончания
            # срока временной блокировки.
            if locked_until != 0:

                failed_attempts = 0
                locked_until = 0

            # Проверяем текущий пароль.
            try:

                password_correct = password_hasher.verify(
                    password_hash,
                    current_password
                )

            except (
                VerificationError,
                InvalidHashError
            ):

                password_correct = False

            # Учитываем неудачные попытки.
            if not password_correct:

                failed_attempts += 1

                if failed_attempts >= MAX_LOGIN_ATTEMPTS:

                    locked_until = (
                        current_time + LOGIN_LOCK_TIME
                    )

                connection.execute("""
                    UPDATE accounts

                    SET failed_attempts = ?,
                        locked_until = ?

                    WHERE user_id = ?
                """, (
                    failed_attempts,
                    locked_until,
                    user_id
                ))

                return False

            # Создаём хеш нового пароля.
            new_password_hash = password_hasher.hash(
                new_password
            )

            # Сохраняем новый пароль.
            # Увеличиваем версию сеанса,
            # чтобы завершить все старые сеансы.
            connection.execute("""
                UPDATE accounts

                SET password_hash = ?,
                    failed_attempts = 0,
                    locked_until = 0,
                    session_version = session_version + 1

                WHERE user_id = ?
            """, (
                new_password_hash,
                user_id
            ))

            # Аннулируем ранее созданные
            # коды восстановления пароля.
            connection.execute("""
                DELETE FROM auth_codes
                WHERE user_id = ?
            """, (user_id,))

    return True


# ========================================
# РЕДАКТИРОВАНИЕ ПРОФИЛЯ
# ========================================

def change_name(user_id, session_version, new_name):
    """Изменение имени пользователя."""

    # Удаляем лишние пробелы по краям.
    new_name = new_name.strip()

    # Проверяем допустимую длину имени.
    if not 2 <= len(new_name) <= 50:

        raise ValueError(
            "Имя должно содержать от 2 до 50 символов."
        )

    with closing(get_connection()) as connection:

        with connection:

            # Обновляем имя только при наличии
            # подтверждённого аккаунта и действующего сеанса.
            cursor = connection.execute("""
                UPDATE users

                SET name = ?

                WHERE id = ?

                AND EXISTS (
                    SELECT 1
                    FROM accounts

                    WHERE accounts.user_id = users.id
                    AND accounts.session_version = ?
                    AND accounts.email_verified = 1
                )
            """, (
                new_name,
                user_id,
                session_version
            ))

            # Проверяем, была ли обновлена запись.
            if cursor.rowcount != 1:

                return None

    return new_name


# ========================================
# УПРАВЛЕНИЕ АВАТАРКАМИ
# ========================================

MAX_AVATAR_SIZE = 5 * 1024 * 1024

AVATAR_DIMENSIONS = (256, 256)

MAX_IMAGE_PIXELS = 20_000_000


def prepare_avatar(image_data):
    """Проверка и обработка загруженного изображения."""

    # Проверяем размер загруженного файла.
    if len(image_data) > MAX_AVATAR_SIZE:

        raise ValueError(
            "Размер изображения не должен "
            "превышать 5 МБ."
        )

    try:

        # Открываем изображение из памяти.
        with Image.open(BytesIO(image_data)) as image:

            # Проверяем настоящий формат файла.
            if image.format not in (
                "PNG", "JPEG", "WEBP"
            ):

                raise ValueError(
                    "Неподдерживаемый формат изображения."
                )

            # Ограничиваем количество пикселей.
            if (
                image.width * image.height
                > MAX_IMAGE_PIXELS
            ):

                raise ValueError(
                    "Слишком большое разрешение изображения."
                )

            # Учитываем ориентацию исходной фотографии.
            image = ImageOps.exif_transpose(image)

            # Приводим изображение к единому формату.
            image = image.convert("RGBA")

            # Обрезаем изображение до квадрата.
            image = ImageOps.fit(
                image,
                AVATAR_DIMENSIONS,
                method=Image.Resampling.LANCZOS
            )

            # Сохраняем обработанное изображение
            # в буфер памяти в формате PNG.
            buffer = BytesIO()

            image.save(
                buffer,
                format="PNG",
                optimize=True
            )

            return buffer.getvalue()

    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError
    ):

        raise ValueError(
            "Не удалось обработать изображение."
        ) from None


def load_avatar(user_id):
    """Загрузка аватарки из базы данных."""

    with closing(get_connection(read_only=True)) as connection:

        record = connection.execute("""
            SELECT image_data
            FROM profile_avatars
            WHERE user_id = ?
        """, (user_id,)).fetchone()

    if record is None:

        return None

    return record[0]


def save_avatar(user_id, session_version, image_data):
    """Сохранение или удаление аватарки."""

    # Подготавливаем изображение перед сохранением.
    if image_data is not None:

        image_data = prepare_avatar(image_data)

    with closing(get_connection()) as connection:

        with connection:

            connection.execute("BEGIN")

            # Проверяем актуальность сеанса.
            account = connection.execute("""
                SELECT user_id

                FROM accounts

                WHERE user_id = ?
                AND session_version = ?
                AND email_verified = 1
            """, (
                user_id,
                session_version
            )).fetchone()

            if account is None:

                return False

            # Если изображение отсутствует,
            # удаляем существующую аватарку.
            if image_data is None:

                connection.execute("""
                    DELETE FROM profile_avatars
                    WHERE user_id = ?
                """, (user_id,))

            else:

                # Добавляем или обновляем аватарку.
                connection.execute("""
                    INSERT INTO profile_avatars (
                        user_id,
                        image_data
                    )
                    VALUES (?, ?)

                    ON CONFLICT(user_id)
                    DO UPDATE SET
                        image_data = excluded.image_data
                """, (
                    user_id,
                    image_data
                ))

    return True


# ========================================
# УДАЛЕНИЕ АККАУНТА
# ========================================

def delete_account(
    user_id,
    session_version,
    password
):
    """Удаление аккаунта после проверки пароля."""

    # Получаем почту текущего пользователя.
    with closing(get_connection()) as connection:

        account = connection.execute("""
            SELECT email
            FROM accounts

            WHERE user_id = ?
            AND session_version = ?
            AND email_verified = 1
        """, (
            user_id,
            session_version
        )).fetchone()

    if account is None:

        return False

    # Используем существующий механизм проверки
    # пароля с защитой от перебора.
    verified_account = authenticate_account(
        account[0],
        password
    )

    if verified_account is None:

        return False

    # Проверяем принадлежность аккаунта
    # и актуальность пользовательского сеанса.
    if (
        verified_account["status"] != "success"
        or verified_account["user_id"] != user_id
        or verified_account["session_version"] != session_version
    ):

        return False

    with closing(get_connection()) as connection:

        with connection:

            connection.execute("BEGIN")

            # Удаляем пользователя только при условии,
            # что версия сеанса не изменилась.
            cursor = connection.execute("""
                DELETE FROM users

                WHERE id = ?

                AND EXISTS (
                    SELECT 1
                    FROM accounts

                    WHERE accounts.user_id = users.id
                    AND accounts.session_version = ?
                    AND accounts.email_verified = 1
                )
            """, (
                user_id,
                session_version
            ))

            # Проверяем результат удаления.
            return cursor.rowcount == 1



# ========================================
# НАСТРОЙКИ ВНЕШНЕГО ВИДА
# ========================================

def load_theme(user_id):
    """Получение сохранённой темы пользователя."""

    with closing(get_connection(read_only=True)) as connection:

        record = connection.execute("""
            SELECT theme
            FROM profile_settings
            WHERE user_id = ?
        """, (user_id,)).fetchone()

    # По умолчанию используется светлая тема.
    if record is None:

        return "light"

    return record[0]


def save_theme(user_id, session_version, theme):
    """Сохранение выбранной темы оформления."""

    # Проверяем допустимость выбранного значения.
    if theme not in ("light", "dark"):

        raise ValueError(
            "Неизвестная тема оформления."
        )

    with closing(get_connection()) as connection:

        with connection:

            connection.execute("BEGIN")

            # Проверяем актуальность сеанса.
            account = connection.execute("""
                SELECT user_id
                FROM accounts

                WHERE user_id = ?
                AND session_version = ?
                AND email_verified = 1
            """, (
                user_id,
                session_version
            )).fetchone()

            if account is None:

                return False

            # Создаём или обновляем настройки.
            connection.execute("""
                INSERT INTO profile_settings (
                    user_id,
                    theme
                )

                VALUES (?, ?)

                ON CONFLICT(user_id)
                DO UPDATE SET
                    theme = excluded.theme
            """, (
                user_id,
                theme
            ))

    return True
