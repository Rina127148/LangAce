"""Отображение теоретических материалов LangAce.

Модуль не управляет тестированием, прогрессом и рекомендациями.
Он получает данные одной темы из theory.json и показывает их учащемуся.
"""

import pandas as pd
import streamlit as st


def render_theory(lesson: dict) -> None:
    """Показать теорию, словарь, примеры и диалоги одной темы."""

    st.subheader('Теория')
    st.caption(lesson['theory_title'])

    # Исходный текст содержит абзацы и вложенные списки Markdown.
    # Не изменяем сами правила и не вставляем HTML из файла.
    with st.container(border=True):
        st.markdown(lesson['theory'])

    # Формирование таблицы словаря на основе данных theory.json.
    st.subheader('Словарик')
    vocabulary = pd.DataFrame(
        lesson['vocabulary'],
        columns=['english', 'translation', 'explanation'],
    ).rename(columns={
        'english': 'Слово / выражение',
        'translation': 'Перевод',
        'explanation': 'Пояснение / пример',
    })
    # Статическая таблица подходит для длинных текстовых пояснений.
    st.table(vocabulary.set_index('Слово / выражение'))

    st.subheader('Примеры предложений')
    with st.container(border=True):
        for number, example in enumerate(lesson['examples'], start=1):
            st.write(f'{number}. {example}')

    st.subheader('Мини-диалоги')
    for dialogue in lesson['dialogues']:
        # В исходнике реплики разделены длинным тире.
        # Оформляем каждую реплику отдельной строкой без изменения слов.
        with st.container(border=True):
            parts = dialogue.split(' — ')
            st.write(parts[0])
            for part in parts[1:]:
                st.write(f'— {part}')
