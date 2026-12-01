"""Отображение итогов тестирования LangAce.

Модуль отображает процент правильных ответов,
статус попытки и подробный разбор заданий.
Обновление учебного прогресса выполняется в основном модуле приложения.
"""

import streamlit as st

from quiz_engine import check_answer


def _format_value(question, value):
    """Преобразует ответ в удобный для показа текст."""
    if value is None:
        return "Нет ответа"

    question_type = question.get("type")

    if question_type == "true_false":
        if type(value) is bool:
            return "Правда" if value else "Ложь"
        return str(value)

    if question_type == "matching":
        if not isinstance(value, dict) or not value:
            return "Нет ответа"

        lines = []
        # Сохраняем исходный порядок левых элементов из задания.
        for pair in question.get("pairs", []):
            left = pair["left"]
            right = value.get(left)
            if right is not None:
                lines.append(f"{left} — {right}")
        return "\n".join(lines) if lines else "Нет ответа"

    if isinstance(value, list):
        separator = " → " if question_type == "ordering" else " "
        return separator.join(str(item) for item in value)

    if isinstance(value, dict):
        return "\n".join(f"{key} — {item}" for key, item in value.items())

    text = str(value).strip()
    return text if text else "Нет ответа"


def _format_expected(question):
    """Возвращает один или несколько правильных вариантов ответа."""
    question_type = question.get("type")

    if question_type == "true_false":
        value = question.get("correct_answer")
        if type(value) is bool:
            return "Правда" if value else "Ложь"
        return "Ключ ответа не указан"

    if question_type == "matching":
        return "\n".join(
            f"{pair['left']} — {pair['right']}"
            for pair in question.get("pairs", [])
        )

    if question_type == "single_choice":
        return str(question.get("correct_answer", "Ключ ответа не указан"))

    if question_type == "ordering":
        order = question.get("correct_order", [])
        return " → ".join(str(item) for item in order)

    if question_type == "listening_true_false_not_given":
        answers = question.get("accepted_answers", [])
        return " / ".join(str(item) for item in answers) or "Ключ ответа не указан"

    if question_type == "word_order":
        answers = question.get("accepted_answers", [])
        return " / ".join(str(item) for item in answers) or "Ключ ответа не указан"

    answers = question.get("accepted_answers", [])
    return " / ".join(str(item) for item in answers) or "Ключ ответа не указан"


def render_attempt_result(attempt):
    """Показывает итог завершённой попытки и разбор каждого вопроса.

    Ожидает словарь из quiz_storage, в котором уже присутствуют:
    status, correct_count, questions и answers.

    Возвращает краткую сводку, чтобы основной app.py мог использовать
    её при обновлении прогресса и навигации.
    """
    if not attempt:
        st.error("Не удалось загрузить результат тестирования.")
        return None

    status = attempt.get("status", "active")
    if status == "active":
        st.warning("Тестирование ещё не завершено.")
        return None

    questions = attempt.get("questions", [])
    answers = attempt.get("answers", {})

    if not questions:
        st.error("В попытке отсутствуют задания.")
        return None

    total = len(questions)

    # Значение из базы является основным. Повторный расчёт нужен
    # только для совместимости со старыми записями без correct_count.
    correct_count = attempt.get("correct_count")
    if correct_count is None:
        correct_count = sum(
            check_answer(question, answers.get(question["id"]))
            for question in questions
        )

    percentage = correct_count / total * 100

    st.title("Результаты тестирования")

    if status == "passed":
        st.success(
            f"Тема пройдена! Правильность ответов — {percentage:.1f}%. "
            "Порог прохождения составляет 90%."
        )
    elif status == "timeout":
        st.warning(
            f"Время тестирования истекло. Попытка не засчитана. "
            f"На момент завершения правильность ответов составляла "
            f"{percentage:.1f}%."
        )
    elif status == "failed":
        st.error(
            f"Тема пока не пройдена. Правильность ответов — "
            f"{percentage:.1f}%. Для прохождения необходимо не менее 90%."
        )
    else:
        st.info(f"Статус попытки: {status}")

    first, second, third = st.columns(3)
    first.metric("Правильные ответы", f"{correct_count} из {total}")
    second.metric("Результат", f"{percentage:.1f}%")
    second.progress(correct_count / total)
    third.metric("Неправильные ответы", total - correct_count)

    st.divider()
    st.subheader("Разбор заданий")
    st.caption("Зелёный маркер — правильный ответ. Красный — неправильный.")

    for index, question in enumerate(questions, start=1):
        question_id = question["id"]
        user_answer = answers.get(question_id)
        is_correct = check_answer(question, user_answer)

        number = question.get("number", index)
        marker = "🟢" if is_correct else "🔴"
        state = "Верно" if is_correct else "Неверно"

        prompt = question.get("prompt") or question.get("instruction") or "Задание"
        title = f"{marker} Задание {number} — {state}"

        with st.expander(title, expanded=False):
            st.write(prompt)

            st.markdown("**Твой ответ:**")
            st.text(_format_value(question, user_answer))

            if not is_correct:
                st.markdown("**Правильный ответ:**")
                st.text(_format_expected(question))

            explanation = question.get("explanation")
            if explanation:
                st.markdown("**Пояснение:**")
                st.write(explanation)

    return {
        "status": status,
        "correct_count": correct_count,
        "total": total,
        "percentage": percentage,
        "passed": status == "passed",
        "module_id": attempt.get("module_id"),
        "kind": attempt.get("kind"),
    }
