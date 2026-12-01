"""Элементы интерфейса заданий LangAce.

Модуль отображает один вопрос и возвращает ответ в формате quiz_engine.
Он не начисляет баллы, не раскрывает ключи и не управляет таймером.
"""

from collections import Counter, defaultdict
import streamlit as st


def _initial_value(key, value):
    """Восстанавливаем ответ, только если виджет ещё не создан."""
    if key not in st.session_state:
        st.session_state[key] = value


def _choice(label, options, previous, key, *, format_func=str):
    """Выбор варианта без автоматически выбранного ответа."""
    _initial_value(key, previous if previous in options else None)
    return st.radio(
        label, options, index=None, key=key, format_func=format_func
    )


def _sequence(question, previous, key):
    """Составление последовательности с учётом повторяющихся слов."""
    tokens = question['tokens']
    counts = Counter(tokens)
    occurrences = defaultdict(int)
    labels = []
    for token in tokens:
        occurrences[token] += 1
        # Два одинаковых слова должны оставаться разными вариантами.
        labels.append(
            f'{token} ({occurrences[token]})' if counts[token] > 1 else token
        )

    # Восстанавливаем прежнюю последовательность по исходным элементам.
    available = list(range(len(tokens)))
    restored = []
    for token in previous or []:
        index = next((i for i in available if tokens[i] == token), None)
        if index is not None:
            restored.append(index)
            available.remove(index)

    _initial_value(key, restored)
    st.caption('Выбирай элементы в нужном порядке. Чтобы изменить порядок, '
               'удали соответствующие элементы и выбери их заново.')
    selected = st.multiselect(
        'Последовательность',
        options=list(range(len(tokens))),
        format_func=lambda i: labels[i],
        key=key,
        placeholder='Выбери элементы по порядку',
    )
    answer = [tokens[i] for i in selected]
    if answer:
        st.write('Твой ответ:')
        # Знаки препинания показываем без лишних пробелов.
        sentence = ' '.join(answer)
        for punctuation in ',.!?;:':
            sentence = sentence.replace(' ' + punctuation, punctuation)
        st.text(sentence)
    return answer or None


def render_question(question: dict, previous_answer=None, *, key_prefix: str):
    """Отображает один вопрос и возвращает текущий ответ.

    key_prefix должен быть постоянным в пределах попытки и вопроса,
    но отличаться у разных попыток. Внешний код сохраняет возвращённое
    значение и передаёт его при повторном открытии вопроса.
    """
    key = f'{key_prefix}_{question["id"]}'
    kind = question['type']
    st.caption(question['instruction'])
    if question.get('fragment'):
        st.caption(f'Фрагмент {question["fragment"]}')
    st.text(question['prompt'])

    # Выбор ответа: один вариант, артикль или аудирование.
    if kind in {'single_choice', 'listening_true_false_not_given'} or (
        kind == 'fill_blank' and 'options' in question
    ):
        return _choice('Выбери ответ', question['options'], previous_answer, key)

    # Логический False является полноценным ответом.
    if kind == 'true_false':
        return _choice('Выбери ответ', [True, False], previous_answer, key,
                       format_func=lambda value: 'Правда' if value else 'Ложь')

    # Свободный ввод без подстановки эталонного ответа.
    if kind in {'fill_blank', 'error_correction', 'rewrite'}:
        _initial_value(key, previous_answer if isinstance(previous_answer, str) else '')
        answer = st.text_input('Твой ответ', key=key)
        return answer if answer.strip() else None

    if kind in {'word_order', 'ordering'}:
        return _sequence(question, previous_answer, key)

    # Сопоставление: варианты справа не раскрывают порядок ключей.
    # Один вариант справа может использоваться в нескольких парах.
    if kind == 'matching':
        previous = previous_answer if isinstance(previous_answer, dict) else {}
        options = sorted({pair['right'] for pair in question['pairs']}, key=str.casefold)
        answer = {}
        for i, pair in enumerate(question['pairs']):
            left = pair['left']
            pair_key = f'{key}_pair_{i}'
            old = previous.get(left)
            _initial_value(pair_key, old if old in options else None)
            selected = st.selectbox(left, options, index=None, key=pair_key,
                                    placeholder='Выбери соответствие')
            if selected is not None:
                answer[left] = selected
        return answer or None

    raise ValueError(f'Неизвестный тип задания: {kind}')
