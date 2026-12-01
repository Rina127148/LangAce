"""Миграция данных LangAce из SQLite в PostgreSQL.

Модуль обеспечивает перенос учётных записей, учебного
каталога, оценок, прогресса и результатов тестирования.

Временные коды подтверждения и браузерные сеансы
не переносятся в целевую базу данных.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import get_setting
from data import get_module_catalog
from database import get_connection, init_db
from auth import init_auth_db
from quiz_storage import init_quiz_db


SOURCE_DB = ROOT / "storage" / "langace_v2.db"

TABLES_IN_ORDER = [
    "users",
    "modules",
    "ratings",
    "progress",
    "quiz_attempts",
    "lesson_activity",
    "accounts",
    "profile_avatars",
    "profile_settings",
    "test_attempts",
]

IDENTITY_TABLES = {
    "users": "id",
    "quiz_attempts": "id",
    "lesson_activity": "id",
    "test_attempts": "id",
}


def main() -> int:
    if not get_setting("DATABASE_URL"):
        print("Ошибка: сначала добавьте DATABASE_URL в файл .env.")
        return 1

    if not SOURCE_DB.is_file():
        print(f"Ошибка: исходная база не найдена: {SOURCE_DB}")
        return 1

    # Инициализация структуры целевой базы данных.
    init_db(get_module_catalog())
    init_auth_db()
    init_quiz_db()

    source = sqlite3.connect(SOURCE_DB)
    source.row_factory = sqlite3.Row

    copied_counts = {}

    try:
        with get_connection() as target:
            for table in TABLES_IN_ORDER:
                exists = source.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                    (table,),
                ).fetchone()

                if exists is None:
                    continue

                rows = source.execute(f'SELECT * FROM "{table}"').fetchall()
                if not rows:
                    copied_counts[table] = 0
                    continue

                columns = [item[1] for item in source.execute(
                    f'PRAGMA table_info("{table}")'
                ).fetchall()]

                placeholders = ", ".join("?" for _ in columns)
                column_sql = ", ".join(f'"{column}"' for column in columns)

                if table == "users" and "id" in columns:
                    conflict_sql = (
                        "ON CONFLICT(id) DO UPDATE SET "
                        "name = excluded.name"
                    )
                    if "created_at" in columns:
                        conflict_sql += ", created_at = excluded.created_at"
                elif table == "modules":
                    conflict_sql = (
                        "ON CONFLICT(id) DO UPDATE SET "
                        "title = excluded.title, category = excluded.category"
                    )
                else:
                    conflict_sql = "ON CONFLICT DO NOTHING"

                sql = (
                    f'INSERT INTO "{table}" ({column_sql}) '
                    f'VALUES ({placeholders}) {conflict_sql}'
                )

                values = []
                for row in rows:
                    converted = []
                    for value in row:
                        if isinstance(value, memoryview):
                            value = bytes(value)
                        converted.append(value)
                    values.append(tuple(converted))

                target.executemany(sql, values)
                copied_counts[table] = len(rows)

            # Синхронизация последовательностей идентификаторов после миграции.
            for table, column in IDENTITY_TABLES.items():
                if table_exists_in_target(target, table):
                    target.execute(
                        f"""
                        SELECT setval(
                            pg_get_serial_sequence('{table}', '{column}'),
                            GREATEST(COALESCE((SELECT MAX({column}) FROM {table}), 1), 1),
                            true
                        )
                        """
                    )

            target.commit()

    finally:
        source.close()

    print("Перенос завершён.")
    print("Количество строк, прочитанных из локальной базы:")
    for table, count in copied_counts.items():
        print(f"  {table}: {count}")
    print("Таблица auth_codes не переносилась: коды подтверждения нужно запросить заново.")
    return 0


def table_exists_in_target(connection, table_name: str) -> bool:
    row = connection.execute(
        """
        SELECT EXISTS (
            SELECT 1 FROM information_schema.tables
            WHERE table_schema = current_schema() AND table_name = ?
        )
        """,
        (table_name,),
    ).fetchone()
    return bool(row and row[0])


if __name__ == "__main__":
    raise SystemExit(main())
