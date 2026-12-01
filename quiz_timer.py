"""Таймер тестирования LangAce.

Обратный отсчёт выполняется на основе времени окончания
попытки, сохранённого в базе данных.
При истечении времени попытка получает статус timeout.
"""

import math
import time

import streamlit as st

from quiz_storage import load_attempt


def format_remaining(seconds: int) -> str:
    """Преобразует количество секунд в формат ММ:СС."""
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes:02d}:{seconds:02d}"


def render_attempt_timer(user_id: int, attempt_id: int, deadline: float) -> None:
    """Показывает обновляющийся таймер активной попытки.

    Используется встроенный st.fragment с обновлением раз в секунду.
    Дедлайн передаётся из базы данных, поэтому повторный запуск страницы
    не создаёт новый 40-минутный интервал.
    """
    if not hasattr(st, "fragment"):
        st.error(
            "Автоматическое обновление таймера недоступно "
            "в текущей версии Streamlit."
        )
        return

    # Фрагмент обновляется независимо от остальной страницы.
    @st.fragment(run_every="1s")
    def _countdown():
        remaining = math.ceil(float(deadline) - time.time())

        if remaining <= 0:
            # load_attempt проверит дедлайн и сохранит статус timeout.
            load_attempt(user_id, attempt_id)
            st.rerun()
            return

        timer_text = format_remaining(remaining)

        if remaining <= 5 * 60:
            st.warning(f"Осталось времени: **{timer_text}**")
        else:
            st.info(f"Осталось времени: **{timer_text}**")

    _countdown()
