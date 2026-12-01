"""Навигация и сохранение ответов на странице тестирования LangAce.

Модуль обеспечивает отображение вопросов, навигацию,
сохранение ответов и контроль времени тестирования.
Порядок вопросов определяется данными сохранённой попытки.
"""

import streamlit as st

from quiz_storage import load_attempt, save_progress, finish_attempt
from quiz_ui import render_question
from quiz_timer import render_attempt_timer


def has_answer(question, answer):
    """Определяет наличие ответа, но не проверяет его правильность.

    Для сопоставления должны быть выбраны все пары; для последовательности
    отмечается наличие хотя бы одного выбранного элемента. False — ответ.
    """
    if answer is None:
        return False
    if question['type'] == 'matching':
        return isinstance(answer, dict) and all(
            pair['left'] in answer and answer[pair['left']] is not None
            for pair in question['pairs']
        )
    if isinstance(answer, str):
        return bool(answer.strip())
    if isinstance(answer, (list, dict)):
        return bool(answer)
    return True


def render_active_attempt(user_id, attempt_id, *, loaded_attempt=None):
    """Отображает один вопрос и навигацию в сохранённой попытке.

    Возвращает словарь попытки из quiz_storage. Если статус уже не active,
    внешний код должен показать результаты. При смене вопроса или статуса
    запускается повторное выполнение страницы через st.rerun().
    """
    # Вызывающий код уже прочитал попытку в этом же проходе страницы.
    # Не храним её в кэше; при любом сохранении БД заново проверяет срок.
    if (loaded_attempt is not None and loaded_attempt["user_id"] == user_id
            and loaded_attempt["id"] == attempt_id):
        attempt = loaded_attempt
    else:
        attempt = load_attempt(user_id, attempt_id)
    # Просроченный тест нельзя продолжить: storage проверяет срок в базе.
    if attempt['status'] != 'active':
        return attempt

    # Таймер использует сохранённое в базе время окончания теста.
    # Обновление страницы не изменяет продолжительность попытки.
    render_attempt_timer(user_id, attempt_id, attempt['deadline'])

    questions = attempt['questions']
    answers = dict(attempt['answers'])
    index = attempt['current_index']
    total = len(questions)
    question = questions[index]
    question_id = question['id']
    prefix = f'quiz_{user_id}_{attempt_id}'

    # Создаём место для верхней навигации. Наполним его после чтения
    # виджета ответа, чтобы отметки учитывали только что введённое значение.
    navigation = st.container()
    st.subheader(f'Вопрос {index + 1} из {total}')
    previous = answers.get(question_id)
    with st.container(border=True):
        answer = render_question(question, previous, key_prefix=prefix)

    # Локальная копия нужна для отображения актуального состояния.
    if answer is None:
        answers.pop(question_id, None)
    else:
        answers[question_id] = answer

    answered = sum(has_answer(q, answers.get(q['id'])) for q in questions)
    target = index

    with navigation:
        st.caption(f'Отвечено: {answered} из {total} · ✓ — есть ответ')
        st.progress(answered / total)
        # Пять кнопок в строке; любые вопросы доступны в любом порядке.
        for start in range(0, total, 5):
            columns = st.columns(5)
            for offset, column in enumerate(columns):
                number = start + offset
                if number >= total:
                    break
                q = questions[number]
                mark = '✓' if has_answer(q, answers.get(q['id'])) else '○'
                if column.button(
                    f'{mark} {number + 1}',
                    key=f'{prefix}_jump_{number}',
                    type='primary' if number == index else 'secondary',
                    use_container_width=True,
                ):
                    target = number

    left, right = st.columns(2)
    if left.button('← Назад', key=f'{prefix}_prev',
                   disabled=index == 0, use_container_width=True):
        target = max(0, index - 1)
    if right.button('Далее →', key=f'{prefix}_next',
                    disabled=index == total - 1, use_container_width=True):
        target = min(total - 1, index + 1)

    st.divider()
    if answered < total:
        st.caption('Можно завершить тест с пропущенными заданиями. '
                   'За них баллы не начисляются.')
    finish = st.button('Завершить тестирование', key=f'{prefix}_finish',
                       use_container_width=True)

    # Сохраняем ответ при любом изменении виджета, а также перед переходом.
    # При простом повторном выполнении страницы не пишем в базу лишний раз.
    if answer != previous or target != index:
        attempt = save_progress(user_id, attempt_id, question_id, answer, target)
        # Если срок истёк во время работы страницы, storage уже зафиксировал итог.
        if attempt['status'] != 'active':
            st.rerun()
            return attempt

    if finish:
        attempt = finish_attempt(user_id, attempt_id)
        st.rerun()
    elif target != index:
        st.rerun()

    return attempt
