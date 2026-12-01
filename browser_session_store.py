"""Постоянные сеансы LangAce. В БД хранится только SHA-256 токена."""
import hashlib
import re
import secrets
import time
from contextlib import closing
from database import get_connection, is_postgres

SESSION_TTL = 30 * 24 * 60 * 60
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}\Z")


def token_digest(token):
    if not isinstance(token, str) or not TOKEN_PATTERN.fullmatch(token):
        return None
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def init_browser_sessions():
    """Добавляем таблицу сеансов, не затрагивая существующие аккаунты."""
    user_type = "BIGINT" if is_postgres() else "INTEGER"
    with closing(get_connection()) as conn, conn:
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS browser_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id {user_type} NOT NULL REFERENCES accounts(user_id) ON DELETE CASCADE,
                session_version INTEGER NOT NULL,
                expires_at BIGINT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS browser_sessions_user_idx ON browser_sessions(user_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS browser_sessions_expiry_idx ON browser_sessions(expires_at)")


def create_browser_session(user_id, session_version):
    """Создаём токен только после успешной проверки пароля и почты."""
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    expires = now + SESSION_TTL
    with closing(get_connection()) as conn, conn:
        cur = conn.execute("""
            INSERT INTO browser_sessions (token_hash, user_id, session_version, expires_at)
            SELECT ?, user_id, session_version, ? FROM accounts
            WHERE user_id = ? AND session_version = ? AND email_verified = 1
        """, (token_digest(token), expires, user_id, session_version))
        if cur.rowcount != 1:
            return None
        # Удаляем истекшие и отозванные сменой пароля токены этого аккаунта.
        conn.execute("""DELETE FROM browser_sessions WHERE user_id = ?
                        AND (expires_at <= ? OR session_version <> ?)""",
                     (user_id, now, session_version))
    return token, expires


def load_browser_session(token, *, include_ratings=False):
    """Одним SELECT проверяем токен и загружаем данные текущего профиля."""
    digest = token_digest(token)
    if digest is None:
        return None
    aggregate = ("string_agg(CAST(p.module_id AS TEXT), ',')" if is_postgres()
                 else "group_concat(p.module_id, ',')")
    # При восстановлении модели получаем оценки вместе с профилем.
    # В обычных переходах оценки не передаём повторно.
    rating_pair = "CAST(r.module_id AS TEXT) || ':' || CAST(r.rating AS TEXT)"
    ratings_aggregate = (f"string_agg({rating_pair}, ',')" if is_postgres()
                         else f"group_concat({rating_pair}, ',')")
    ratings_column = (f", (SELECT {ratings_aggregate} FROM ratings r WHERE r.user_id = a.user_id)"
                      if include_ratings else "")
    with closing(get_connection(read_only=True)) as conn:
        row = conn.execute(f"""
            SELECT a.user_id, u.name, a.email, a.session_version,
                   COALESCE(s.theme, 'light'), v.image_data,
                   (SELECT {aggregate} FROM progress p WHERE p.user_id = a.user_id)
                   {ratings_column}
            FROM browser_sessions b
            JOIN accounts a ON a.user_id = b.user_id AND a.session_version = b.session_version
            JOIN users u ON u.id = a.user_id
            LEFT JOIN profile_settings s ON s.user_id = a.user_id
            LEFT JOIN profile_avatars v ON v.user_id = a.user_id
            WHERE b.token_hash = ? AND b.expires_at > ? AND a.email_verified = 1
        """, (digest, int(time.time()))).fetchone()
    if row is None:
        return None
    profile = {"theme": row[4], "avatar": row[5],
               "completed": {int(x) for x in row[6].split(',')} if row[6] else set()}
    if include_ratings:
        profile["ratings"] = dict(
            tuple(map(int, pair.split(":"))) for pair in row[7].split(",")
        ) if row[7] else {}
    return ({"status": "success", "user_id": row[0], "name": row[1],
             "email": row[2], "session_version": row[3]}, profile)


def revoke_browser_session(token):
    """Отзываем ровно этот токен; другие устройства остаются авторизованы."""
    digest = token_digest(token)
    if digest is None:
        return
    with closing(get_connection()) as conn, conn:
        conn.execute("DELETE FROM browser_sessions WHERE token_hash = ?", (digest,))
