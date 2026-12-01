"""Чтение настроек из .env (локально) или Streamlit Secrets (в облаке)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Загружаем локальный .env, если он существует.
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)


def get_setting(name: str, default=None):
    """Получить настройку сначала из переменных среды, затем из st.secrets."""
    value = os.getenv(name)
    if value not in (None, ""):
        return value

    try:
        import streamlit as st

        value = st.secrets.get(name)
        if value not in (None, ""):
            return value
    except Exception:
        # Вне Streamlit или при отсутствии secrets.toml используем default.
        pass

    return default
