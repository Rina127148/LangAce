"""Автоматическая проверка учебных заданий LangAce.

Модуль не зависит от Streamlit, базы данных и модели Funk SVD.
Одно полностью выполненное задание оценивается в один балл.
"""

import re
import unicodedata
from collections import Counter


TEXT_TYPES = {"fill_blank", "error_correction", "rewrite", "word_order"}


def normalize_text(value: str) -> str:
    """Устраняет технические различия при вводе текста.

    Не удаляет апострофы, знаки препинания и окончания слов:
    они могут быть важны для изучаемого грамматического правила.
    """
    if not isinstance(value, str):
        raise TypeError("Ожидается строка.")

    # Приводим Unicode и типографские апострофы к единому виду.
    value = unicodedata.normalize("NFC", value)
    value = value.replace("’", "'").replace("‘", "'")

    # Убираем лишние пробелы, в том числе перед знаками препинания.
    value = " ".join(value.split())
    value = re.sub(r"\s+([,.!?;:])", r"\1", value)

    # Регистр букв не влияет на результат проверки свободного текста.
    return value.casefold()


def check_answer(question: dict, answer) -> bool:
    """Проверяет один ответ по ключу из JSON.

    Формат answer зависит от type:
    - текстовые задания: строка;
    - word_order: список выбранных элементов в нужном порядке;
    - matching: словарь {левая часть: правая часть};
    - single_choice и аудирование: строка выбранного варианта;
    - true_false: логическое значение True или False;
    - ordering: список элементов в выбранном порядке.
    None означает, что пользователь ещё не ответил.
    """
    kind = question["type"]
    if answer is None:
        return False

    # Сопоставление: все пары должны быть правильными.
    # Одна и та же правая часть может использоваться несколько раз.
    if kind == "matching":
        expected = {pair["left"]: pair["right"] for pair in question["pairs"]}
        return isinstance(answer, dict) and answer == expected

    # Проверяем именно выбранный вариант, а не его порядковый номер:
    # при перемешивании вариантов индексы будут меняться.
    if kind == "single_choice":
        return isinstance(answer, str) and answer == question["correct_answer"]

    # False является полноценным ответом, а не отсутствием ответа.
    if kind == "true_false":
        return type(answer) is bool and answer == question["correct_answer"]

    if kind == "listening_true_false_not_given":
        return isinstance(answer, str) and answer in question["accepted_answers"]

    # Например, расположение наречий по частоте действия.
    if kind == "ordering":
        return isinstance(answer, list) and answer == question["correct_order"]

    # Собираем предложение из выбранных слов и знаков препинания.
    if kind == "word_order":
        if not isinstance(answer, list) or not all(isinstance(t, str) for t in answer):
            return False
        # Нельзя использовать слово больше раз, чем оно дано в задании.
        if Counter(answer) - Counter(question["tokens"]):
            return False
        answer = " ".join(answer)

    if kind in TEXT_TYPES:
        if not isinstance(answer, str) or not answer.strip():
            return False

        # Если у пропуска есть готовые варианты (например, без артикля),
        # сравниваем выбранную строку с ключом без преобразований.
        if kind == "fill_blank" and "options" in question:
            return answer in question["accepted_answers"]

        normalized = normalize_text(answer)
        return any(
            normalized == normalize_text(expected)
            for expected in question["accepted_answers"]
        )

    # Неизвестный тип — ошибка в данных, а не ошибка учащегося.
    raise ValueError(f"Неизвестный тип задания: {kind}")
