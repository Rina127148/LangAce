"""Диагностика конфигурации и зависимостей приложения LangAce."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import get_setting
from data import get_module_catalog, generate_synthetic_matrix
from database import get_connection, init_db, is_postgres
from auth import init_auth_db
from quiz_storage import init_quiz_db


def main() -> int:
    print("Проверка проекта LangAce")
    print(f"Python: {sys.version.split()[0]}")

    # Проверяем, что основные зависимости импортируются.
    try:
        import streamlit
        import numpy
        import pandas
        import plotly
        import psycopg
        import argon2
        import email_validator
    except ImportError as error:
        print(f"Не найдена зависимость: {error.name}")
        print("Выполните: pip install -r requirements.txt")
        return 1

    print("Основные библиотеки: OK")

    catalog = get_module_catalog()
    matrix = generate_synthetic_matrix()

    if catalog.empty or matrix.empty:
        print("Ошибка: каталог или матрица пусты.")
        return 1

    print(f"Каталог: {len(catalog)} учебных модулей")
    print(f"Матрица: {matrix.shape[0]} × {matrix.shape[1]}")
    print(f"Заполненность: {matrix.notna().to_numpy().mean() * 100:.1f}%")

    required_files = [
        ROOT / "content" / "theory.json",
        ROOT / "content" / "questions.json",
        ROOT / "content" / "listening.json",
        ROOT / "audio" / "daily_routines.mp3",
        ROOT / "audio" / "improving_english.mp3",
        ROOT / "audio" / "different_generations.mp3",
        ROOT / "audio" / "work.mp3",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required_files if not path.is_file()]
    if missing:
        print("Не найдены материалы:")
        for name in missing:
            print(f"  - {name}")
        return 1

    print("Наличие учебных материалов и аудиофайлов: OK")

    # Создаём таблицы, если их ещё нет.
    init_db(catalog)
    init_auth_db()
    init_quiz_db()

    # Проверяем фактическое подключение, не выводя строку подключения.
    with get_connection() as connection:
        connection.execute("SELECT 1").fetchone()

    storage_name = "Neon PostgreSQL" if is_postgres() else "локальная SQLite"
    print(f"Подключение к базе данных ({storage_name}): OK")

    if not get_setting("AUTH_SECRET_KEY"):
        print("Предупреждение: не задан AUTH_SECRET_KEY — подтверждение почты не заработает.")
    else:
        print("AUTH_SECRET_KEY: задан")

    mail_settings = [
        "SMTP_HOST",
        "SMTP_USER",
        "SMTP_PASSWORD",
    ]
    if all(get_setting(name) for name in mail_settings):
        print("SMTP-параметры: заполнены (письмо не отправлялось).")
    else:
        print("Предупреждение: SMTP-параметры Mail.ru заполнены не полностью.")

    print("Проверка завершена.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
