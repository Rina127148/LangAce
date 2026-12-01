"""Работа с локальной SQLite и удалённой PostgreSQL (Neon).

При наличии DATABASE_URL используется PostgreSQL.
В противном случае используется SQLite (storage/langace_v2.db).
Для параметризации SQL-запросов применяется единый интерфейс.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from contextlib import closing
from threading import Lock
import atexit

from config import get_setting

BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
DB_PATH = STORAGE_DIR / "langace_v2.db"

DEFAULT_PROFILE_ID = 1


try:
    import psycopg
    from psycopg.rows import tuple_row

    DATABASE_ERRORS = (sqlite3.Error, psycopg.Error)
except ImportError:  # Локальный режим SQLite работает и без psycopg.
    psycopg = None
    tuple_row = None
    DATABASE_ERRORS = (sqlite3.Error,)


try:
    from psycopg_pool import ConnectionPool
except ImportError:
    ConnectionPool = None

# Один небольшой потокобезопасный пул на процесс и адрес БД.
# Соединение выдаётся исключительно одному вызывающему коду за раз.
_pools = {}
_pool_lock = Lock()


def _get_pool(database_url):
    if ConnectionPool is None:
        raise RuntimeError("Установите psycopg-pool: python -m pip install psycopg-pool")
    with _pool_lock:
        pool = _pools.get(database_url)
        if pool is None:
            pool = ConnectionPool(
                conninfo=database_url,
                kwargs={"connect_timeout": 15, "row_factory": tuple_row,
                        "prepare_threshold": None},
                min_size=0, max_size=4, timeout=20,
                max_idle=120, max_lifetime=1800, open=False,
            )
            pool.open()
            _pools[database_url] = pool
        return pool


@atexit.register
def _close_pools():
    for pool in _pools.values():
        pool.close()


def is_postgres() -> bool:
    """Возвращает True, если задан URL удалённой PostgreSQL."""
    return bool(get_setting("DATABASE_URL"))


def _convert_placeholders(sql: str) -> str:
    """Заменяет ? на %s, не затрагивая знаки внутри SQL-строк и комментариев."""
    result = []
    quote = None
    in_line_comment = False
    in_block_comment = False
    i = 0

    while i < len(sql):
        char = sql[i]
        next_char = sql[i + 1] if i + 1 < len(sql) else ""

        if in_line_comment:
            result.append(char)
            if char == "\n":
                in_line_comment = False
            i += 1
            continue

        if in_block_comment:
            result.append(char)
            if char == "*" and next_char == "/":
                result.append(next_char)
                i += 2
                in_block_comment = False
            else:
                i += 1
            continue

        if quote:
            result.append(char)
            if char == quote:
                # Удвоенная кавычка внутри строки не завершает строку.
                if next_char == quote:
                    result.append(next_char)
                    i += 2
                    continue
                quote = None
            elif char == "\\" and next_char:
                result.append(next_char)
                i += 2
                continue
            i += 1
            continue

        if char == "-" and next_char == "-":
            result.extend((char, next_char))
            i += 2
            in_line_comment = True
            continue

        if char == "/" and next_char == "*":
            result.extend((char, next_char))
            i += 2
            in_block_comment = True
            continue

        if char in ("'", '"'):
            quote = char
            result.append(char)
            i += 1
            continue

        result.append("%s" if char == "?" else char)
        i += 1

    return "".join(result)


class PostgresConnection:
    """Адаптер SQLite-подобного API; возвращает соединение в пул после работы."""

    def __init__(self, connection, pool):
        self._connection = connection
        self._pool = pool
        self._released = False

    def _ensure_open(self):
        # Защита от использования адаптера после возврата соединения в пул.
        if self._released:
            raise sqlite3.ProgrammingError("Соединение уже возвращено в пул.")

    def execute(self, sql, parameters=()):
        self._ensure_open()
        sql = sql.replace("BEGIN IMMEDIATE", "BEGIN")
        return self._connection.execute(_convert_placeholders(sql), parameters or ())

    def executemany(self, sql, parameter_rows):
        self._ensure_open()
        sql = sql.replace("BEGIN IMMEDIATE", "BEGIN")
        # В psycopg 3 executemany является методом курсора, а не соединения.
        with self._connection.cursor() as cursor:
            cursor.executemany(_convert_placeholders(sql), parameter_rows)

    def commit(self):
        self._ensure_open()
        return self._connection.commit()

    def rollback(self):
        self._ensure_open()
        return self._connection.rollback()

    def close(self):
        if not self._released:
            self._released = True
            # Пул очищает незавершённую транзакцию и отбрасывает сломанные соединения.
            self._pool.putconn(self._connection)

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if exc_type is None:
                self.commit()
            else:
                self.rollback()
        finally:
            self.close()
        return False

    def __getattr__(self, name):
        self._ensure_open()
        return getattr(self._connection, name)


def get_connection(*, read_only=False):
    """Получить соединение из пула или открыть локальный файл SQLite.

    read_only используется только в функциях чтения: автокоммит избавляет
    отдельные SELECT от лишних BEGIN и ROLLBACK. Записи остаются транзакционными.
    """
    database_url = get_setting("DATABASE_URL")
    if database_url:
        if psycopg is None:
            raise RuntimeError("Для удалённой базы установите psycopg[binary].")
        pool = _get_pool(database_url)
        connection = pool.getconn()
        try:
            connection.autocommit = read_only
        except BaseException:
            pool.putconn(connection)
            raise
        return PostgresConnection(connection, pool)

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=20, check_same_thread=False)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def table_exists(connection, table_name: str) -> bool:
    """Проверить наличие таблицы одинаковым способом в SQLite и PostgreSQL."""
    if is_postgres():
        row = connection.execute(
            """
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.tables
                WHERE table_schema = current_schema()
                  AND table_name = ?
            )
            """,
            (table_name,),
        ).fetchone()
        return bool(row and row[0])

    row = connection.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table' AND name = ?
        """,
        (table_name,),
    ).fetchone()
    return row is not None


def rows_as_dicts(cursor, rows):
    """Преобразовать строки курсора в словари по названиям столбцов."""
    if not rows:
        return []

    columns = [
        description.name if hasattr(description, "name") else description[0]
        for description in cursor.description
    ]
    return [
        dict(zip(columns, row))
        for row in rows
    ]


def _identity_type() -> str:
    return (
        "BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY"
        if is_postgres()
        else "INTEGER PRIMARY KEY AUTOINCREMENT"
    )


def init_db(catalog):
    """Создать таблицы приложения и синхронизировать каталог модулей."""
    identity = _identity_type()
    user_id_type = "BIGINT" if is_postgres() else "INTEGER"
    timestamp_default = (
        "(CURRENT_TIMESTAMP::text)"
        if is_postgres()
        else "CURRENT_TIMESTAMP"
    )

    with closing(get_connection()) as connection:
        with connection:
            connection.execute(f"""
                CREATE TABLE IF NOT EXISTS users (
                    id {identity},
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT {timestamp_default}
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS modules (
                    id INTEGER PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL
                )
            """)

            connection.execute(f"""
                CREATE TABLE IF NOT EXISTS ratings (
                    user_id {user_id_type} NOT NULL,
                    module_id INTEGER NOT NULL,
                    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 10),
                    PRIMARY KEY (user_id, module_id),
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY (module_id) REFERENCES modules(id)
                )
            """)

            connection.execute(f"""
                CREATE TABLE IF NOT EXISTS progress (
                    user_id {user_id_type} NOT NULL,
                    module_id INTEGER NOT NULL,
                    completed_at TEXT NOT NULL DEFAULT {timestamp_default},
                    PRIMARY KEY (user_id, module_id),
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY (module_id) REFERENCES modules(id)
                )
            """)

            connection.execute(f"""
                CREATE TABLE IF NOT EXISTS quiz_attempts (
                    id {identity},
                    user_id {user_id_type} NOT NULL,
                    module_id INTEGER NOT NULL,
                    is_correct INTEGER NOT NULL CHECK (is_correct IN (0, 1)),
                    attempted_at TEXT NOT NULL DEFAULT {timestamp_default},
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY (module_id) REFERENCES modules(id)
                )
            """)

            connection.execute(f"""
                CREATE TABLE IF NOT EXISTS lesson_activity (
                    id {identity},
                    user_id {user_id_type} NOT NULL,
                    module_id INTEGER NOT NULL,
                    event_type TEXT NOT NULL
                        CHECK (event_type IN ('completed', 'uncompleted')),
                    occurred_at TEXT NOT NULL DEFAULT {timestamp_default},
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY (module_id) REFERENCES modules(id)
                )
            """)

            # Синхронизация завершённых уроков с журналом активности.
            connection.execute("""
                INSERT INTO lesson_activity (
                    user_id, module_id, event_type, occurred_at
                )
                SELECT p.user_id, p.module_id, 'completed', p.completed_at
                FROM progress AS p
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM lesson_activity AS a
                    WHERE a.user_id = p.user_id
                      AND a.module_id = p.module_id
                )
            """)

            # Служебный локальный профиль нужен для совместимости с CLI.
            service_profile = connection.execute("""
                INSERT INTO users (id, name)
                VALUES (?, ?)
                ON CONFLICT(id) DO NOTHING
            """, (DEFAULT_PROFILE_ID, "Учащийся"))

            # Пакетное добавление и обновление учебных модулей одним SQL-запросом.
            modules = [(int(m.module_id), str(m.title), str(m.category))
                       for m in catalog.itertuples(index=False)]
            if modules:
                placeholders = ", ".join(["(?, ?, ?)"] * len(modules))
                params = tuple(value for row in modules for value in row)
                connection.execute(f"""
                    INSERT INTO modules (id, title, category)
                    VALUES {placeholders}
                    ON CONFLICT(id) DO UPDATE SET
                        title = excluded.title, category = excluded.category
                """, params)

            # При создании служебного профиля синхронизируем identity один раз.
            # Скрипт миграции отдельно обновляет счётчики после переноса старых ID.
            if is_postgres() and service_profile.rowcount == 1:
                connection.execute("""
                    SELECT setval(
                        pg_get_serial_sequence('users', 'id'),
                        GREATEST(COALESCE((SELECT MAX(id) FROM users), 1), 1),
                        true
                    )
                """)


def save_ratings(ratings, profile_id=DEFAULT_PROFILE_ID):
    """Сохранить набор из 5–10 оценок пользователя."""
    if not 5 <= len(ratings) <= 10:
        raise ValueError("Необходимо оценить от 5 до 10 модулей.")

    for rating in ratings.values():
        if type(rating) is not int or not 1 <= rating <= 10:
            raise ValueError("Оценка должна быть целым числом от 1 до 10.")

    with closing(get_connection()) as connection:
        with connection:
            connection.execute(
                "DELETE FROM ratings WHERE user_id = ?",
                (profile_id,),
            )
            connection.executemany("""
                INSERT INTO ratings (user_id, module_id, rating)
                VALUES (?, ?, ?)
            """, [
                (profile_id, int(module_id), rating)
                for module_id, rating in ratings.items()
            ])


def save_module_rating(module_id, rating, profile_id=DEFAULT_PROFILE_ID):
    """Сохранить или обновить личную оценку одной учебной темы.

    Оценка темы — субъективное предпочтение пользователя для SVD.
    Она хранится отдельно от процентов правильных ответов в тестах.
    """
    if isinstance(module_id, bool) or not isinstance(module_id, int) or module_id < 1:
        raise ValueError("Некорректный номер учебной темы.")

    if isinstance(rating, bool) or not isinstance(rating, int) or not 1 <= rating <= 10:
        raise ValueError("Оценка темы должна быть целым числом от 1 до 10.")

    with closing(get_connection()) as connection:
        with connection:
            connection.execute("""
                INSERT INTO ratings (user_id, module_id, rating)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id, module_id)
                DO UPDATE SET rating = excluded.rating
            """, (profile_id, module_id, rating))


def load_ratings(profile_id=DEFAULT_PROFILE_ID):
    """Загрузить сохранённые оценки в формате {module_id: rating}."""
    with closing(get_connection(read_only=True)) as connection:
        rows = connection.execute("""
            SELECT module_id, rating
            FROM ratings
            WHERE user_id = ?
            ORDER BY module_id
        """, (profile_id,)).fetchall()

    return {module_id: rating for module_id, rating in rows}


def complete_module(module_id, profile_id=DEFAULT_PROFILE_ID):
    """Отметить модуль пройденным и записать событие в историю."""
    with closing(get_connection()) as connection:
        with connection:
            cursor = connection.execute("""
                INSERT INTO progress (user_id, module_id)
                VALUES (?, ?)
                ON CONFLICT(user_id, module_id) DO NOTHING
            """, (profile_id, int(module_id)))

            if cursor.rowcount == 1:
                connection.execute("""
                    INSERT INTO lesson_activity (
                        user_id, module_id, event_type
                    )
                    VALUES (?, ?, 'completed')
                """, (profile_id, int(module_id)))


def load_progress(profile_id=DEFAULT_PROFILE_ID):
    """Получить множество идентификаторов пройденных модулей."""
    with closing(get_connection(read_only=True)) as connection:
        rows = connection.execute("""
            SELECT module_id
            FROM progress
            WHERE user_id = ?
        """, (profile_id,)).fetchall()

    return {row[0] for row in rows}


def uncomplete_module(module_id, profile_id=DEFAULT_PROFILE_ID):
    """Снять отметку о прохождении и записать событие в историю."""
    with closing(get_connection()) as connection:
        with connection:
            cursor = connection.execute("""
                DELETE FROM progress
                WHERE user_id = ? AND module_id = ?
            """, (profile_id, int(module_id)))

            if cursor.rowcount == 1:
                connection.execute("""
                    INSERT INTO lesson_activity (
                        user_id, module_id, event_type
                    )
                    VALUES (?, ?, 'uncompleted')
                """, (profile_id, int(module_id)))


def save_quiz_attempt(module_id, is_correct, profile_id):
    """Сохранить ответ в короткой проверке знаний."""
    with closing(get_connection()) as connection:
        with connection:
            connection.execute("""
                INSERT INTO quiz_attempts (user_id, module_id, is_correct)
                VALUES (?, ?, ?)
            """, (
                profile_id,
                int(module_id),
                int(bool(is_correct)),
            ))


def load_quiz_summary(profile_id, module_id=None):
    """Получить статистику коротких проверок знаний."""
    with closing(get_connection(read_only=True)) as connection:
        if module_id is None:
            record = connection.execute("""
                SELECT COUNT(*), COALESCE(SUM(is_correct), 0)
                FROM quiz_attempts
                WHERE user_id = ?
            """, (profile_id,)).fetchone()
        else:
            record = connection.execute("""
                SELECT COUNT(*), COALESCE(SUM(is_correct), 0)
                FROM quiz_attempts
                WHERE user_id = ? AND module_id = ?
            """, (profile_id, int(module_id))).fetchone()

    total_attempts = int(record[0] or 0)
    correct_attempts = int(record[1] or 0)
    return {
        "total_attempts": total_attempts,
        "correct_attempts": correct_attempts,
        "incorrect_attempts": total_attempts - correct_attempts,
        "accuracy": (
            correct_attempts / total_attempts * 100
            if total_attempts else 0.0
        ),
    }


def load_test_summary(profile_id, module_id=None, *, schema_ready=False):
    """Получить статистику завершённых полноценных тестов."""
    empty_result = {
        "total_attempts": 0,
        "passed_attempts": 0,
        "failed_attempts": 0,
        "timeout_attempts": 0,
        "correct_answers": 0,
        "total_questions": 0,
        "accuracy": 0.0,
    }

    with closing(get_connection(read_only=True)) as connection:
        if not schema_ready and not table_exists(connection, "test_attempts"):
            return empty_result

        if module_id is None:
            rows = connection.execute("""
                SELECT status, correct_count, questions_json
                FROM test_attempts
                WHERE user_id = ? AND status != 'active'
            """, (profile_id,)).fetchall()
        else:
            rows = connection.execute("""
                SELECT status, correct_count, questions_json
                FROM test_attempts
                WHERE user_id = ? AND module_id = ?
                  AND status != 'active'
            """, (profile_id, int(module_id))).fetchall()

    result = dict(empty_result)
    for status, correct_count, questions_json in rows:
        try:
            question_count = len(json.loads(questions_json))
        except (TypeError, ValueError, json.JSONDecodeError):
            question_count = 0

        result["total_attempts"] += 1
        result["correct_answers"] += int(correct_count or 0)
        result["total_questions"] += question_count

        if status == "passed":
            result["passed_attempts"] += 1
        elif status == "failed":
            result["failed_attempts"] += 1
        elif status == "timeout":
            result["timeout_attempts"] += 1

    if result["total_questions"]:
        result["accuracy"] = (
            result["correct_answers"] / result["total_questions"] * 100
        )

    return result


def load_activity(profile_id, event_type=None, limit=100, *, schema_ready=False):
    """Получить объединённую историю уроков и тестирования."""
    with closing(get_connection(read_only=True)) as connection:
        test_table_exists = schema_ready or table_exists(connection, "test_attempts")

        if not test_table_exists:
            cursor = connection.execute("""
                SELECT
                    activity.occurred_at,
                    activity.event_type,
                    modules.title,
                    modules.category
                FROM (
                    SELECT
                        id, module_id, occurred_at, event_type,
                        0 AS source_order
                    FROM lesson_activity
                    WHERE user_id = ?

                    UNION ALL

                    SELECT
                        id, module_id, attempted_at AS occurred_at,
                        CASE WHEN is_correct = 1
                             THEN 'quiz_correct'
                             ELSE 'quiz_incorrect' END AS event_type,
                        1 AS source_order
                    FROM quiz_attempts
                    WHERE user_id = ?
                ) AS activity
                JOIN modules ON modules.id = activity.module_id
                WHERE (CAST(? AS TEXT) IS NULL OR activity.event_type = ?)
                ORDER BY activity.occurred_at DESC,
                         activity.source_order DESC,
                         activity.id DESC
                LIMIT ?
            """, (
                profile_id, profile_id, event_type, event_type, limit
            ))
        else:
            finished_at_expression = (
                "to_char(to_timestamp(test_attempts.finished_at), "
                "'YYYY-MM-DD HH24:MI:SS')"
                if is_postgres()
                else "datetime(test_attempts.finished_at, 'unixepoch')"
            )
            query = f"""
                SELECT
                    activity.occurred_at,
                    activity.event_type,
                    activity.title,
                    activity.category
                FROM (
                    SELECT
                        legacy_activity.id,
                        legacy_activity.occurred_at,
                        legacy_activity.event_type,
                        modules.title,
                        modules.category,
                        legacy_activity.source_order
                    FROM (
                        SELECT
                            id, module_id, occurred_at, event_type,
                            0 AS source_order
                        FROM lesson_activity
                        WHERE user_id = ?

                        UNION ALL

                        SELECT
                            id, module_id, attempted_at AS occurred_at,
                            CASE WHEN is_correct = 1
                                 THEN 'quiz_correct'
                                 ELSE 'quiz_incorrect' END AS event_type,
                            1 AS source_order
                        FROM quiz_attempts
                        WHERE user_id = ?
                    ) AS legacy_activity
                    JOIN modules ON modules.id = legacy_activity.module_id

                    UNION ALL

                    SELECT
                        test_attempts.id,
                        {finished_at_expression} AS occurred_at,
                        CASE test_attempts.status
                            WHEN 'passed' THEN 'test_passed'
                            WHEN 'failed' THEN 'test_failed'
                            WHEN 'timeout' THEN 'test_timeout'
                        END AS event_type,
                        COALESCE(modules.title, 'Контрольный тест') AS title,
                        COALESCE(
                            modules.category,
                            'Контрольное тестирование'
                        ) AS category,
                        2 AS source_order
                    FROM test_attempts
                    LEFT JOIN modules
                        ON modules.id = test_attempts.module_id
                    WHERE test_attempts.user_id = ?
                      AND test_attempts.status != 'active'
                      AND test_attempts.finished_at IS NOT NULL
                ) AS activity
                WHERE (CAST(? AS TEXT) IS NULL OR activity.event_type = ?)
                ORDER BY activity.occurred_at DESC,
                         activity.source_order DESC,
                         activity.id DESC
                LIMIT ?
            """
            cursor = connection.execute(query, (
                profile_id, profile_id, profile_id,
                event_type, event_type, limit
            ))

        rows = cursor.fetchall()
        return rows_as_dicts(cursor, rows)


def reset_learning_progress(profile_id, session_version):
    """Удалить учебные результаты только при действительном сеансе."""
    with closing(get_connection()) as connection:
        with connection:
            connection.execute("BEGIN")
            account = connection.execute("""
                SELECT user_id
                FROM accounts
                WHERE user_id = ?
                  AND session_version = ?
                  AND email_verified = 1
            """, (profile_id, session_version)).fetchone()

            if account is None:
                return False

            connection.execute(
                "DELETE FROM progress WHERE user_id = ?",
                (profile_id,),
            )
            connection.execute(
                "DELETE FROM quiz_attempts WHERE user_id = ?",
                (profile_id,),
            )

            if table_exists(connection, "test_attempts"):
                connection.execute(
                    "DELETE FROM test_attempts WHERE user_id = ?",
                    (profile_id,),
                )

            connection.execute(
                "DELETE FROM lesson_activity WHERE user_id = ?",
                (profile_id,),
            )

    return True
