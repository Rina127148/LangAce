"""Подготовка данных для рекомендательной системы учебных модулей английского языка.

Файл отвечает за три задачи:
1. Загрузка каталога из файла content/catalog.json.
2. Генерацию разреженной матрицы оценок 120 пользователей.
3. Добавление оценок нового пользователя к матрице.

В матрице строки соответствуют пользователям (идентификаторы с 0),
столбцы — номерам модулей (с 1). Неизвестные оценки обозначены NaN.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


# Путь строится относительно data.py, а не текущей папки терминала.
CATALOG_PATH = Path(__file__).resolve().parent / "content" / "catalog.json"


def _load_catalog() -> list[dict]:
    """Загрузка и проверка каталога учебных модулей."""
    with CATALOG_PATH.open(encoding="utf-8-sig") as file:
        records = json.load(file)

    if not isinstance(records, list) or not records:
        raise ValueError("Каталог должен быть непустым списком тем.")

    for item in records:
        if not isinstance(item, dict) or type(item.get("module_id")) is not int:
            raise ValueError("У каждой темы должен быть целочисленный module_id.")
        for field in ("category", "title"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"У темы {item['module_id']} не заполнено поле {field}.")

    # Сортировка нужна, чтобы столбцы матрицы совпадали с номерами тем.
    records.sort(key=lambda item: item["module_id"])
    ids = [item["module_id"] for item in records]
    if ids != list(range(1, len(records) + 1)):
        raise ValueError("Номера тем должны быть последовательными и уникальными.")
    return records


_CATALOG = _load_catalog()
# Формирование последовательности категорий и названий учебных модулей.
MODULES = tuple((item["category"], item["title"]) for item in _CATALOG)

# Параметры синтетической выборки.
N_USERS = 120
N_MODULES = len(MODULES)
DENSITY = 0.20          # Известно 20 % оценок; остальные значения отсутствуют.
TRUE_FACTORS = 3        # Число скрытых факторов при генерации «истинных» оценок.
NOISE_STD = 0.45        # Стандартное отклонение случайного шума.
MIN_RATING = 1
MAX_RATING = 10
RANDOM_SEED = 42


def get_module_catalog() -> pd.DataFrame:
    """Вернуть каталог с колонками module_id, category, title.

    Номера module_id начинаются с 1: эти номера пользователь увидит в меню.
    """
    return pd.DataFrame(
        [
            {"module_id": number, "category": category, "title": title}
            for number, (category, title) in enumerate(MODULES, start=1)
        ]
    )


def generate_synthetic_matrix(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Создать матрицу 120 × N_MODULES с 20 % известных целочисленных оценок.

    Сначала генерируются скрытые векторы пользователей P и модулей Q.
    Затем вычисляются оценки по модели
        r_ui = mu + b_u + b_i + p_u @ q_i + epsilon,
    где epsilon — случайный шум. Результат округляется и обрезается до [1, 10].
    Отсутствующие оценки заменяются на NaN, а не на 0.
    """
    rng = np.random.default_rng(seed)

    # Скрытые факторы определяют предпочтения пользователя и свойства темы.
    user_factors = rng.normal(0.0, 0.6, size=(N_USERS, TRUE_FACTORS))
    module_factors = rng.normal(0.0, 0.6, size=(N_MODULES, TRUE_FACTORS))

    # Смещения задают склонность пользователя ставить высокие/низкие оценки
    # и среднюю привлекательность каждого учебного модуля.
    user_biases = rng.normal(0.0, 0.8, size=N_USERS)
    module_biases = rng.normal(0.0, 0.7, size=N_MODULES)

    # Матричное произведение сразу вычисляет все p_u^T q_i.
    interaction = user_factors @ module_factors.T
    noise = rng.normal(0.0, NOISE_STD, size=(N_USERS, N_MODULES))

    # Полная матрица «истинных» оценок до удаления части значений.
    full_ratings = (
        6.0
        + user_biases[:, np.newaxis]
        + module_biases[np.newaxis, :]
        + interaction
        + noise
    )

    # Оценки по условию целые и лежат в интервале от 1 до 10.
    full_ratings = np.clip(np.rint(full_ratings), MIN_RATING, MAX_RATING)

    # Ровно 20 % ячеек выбираются случайно, без повторений.
    cell_count = N_USERS * N_MODULES
    observed_count = round(cell_count * DENSITY)
    chosen_positions = rng.choice(cell_count, size=observed_count, replace=False)

    # Булева маска: True — оценка известна, False — отсутствует.
    observed_mask = np.zeros(cell_count, dtype=bool)
    observed_mask[chosen_positions] = True
    observed_mask = observed_mask.reshape(N_USERS, N_MODULES)

    # Скрываем остальные 80 % оценок (NaN обозначает неизвестное значение).
    sparse_ratings = np.where(observed_mask, full_ratings, np.nan)

    # Внешние номера тем — 1..N_MODULES, индексы пользователей — 0..119.
    matrix = pd.DataFrame(
        sparse_ratings,
        index=range(N_USERS),
        columns=range(1, N_MODULES + 1),
        dtype=float,
    )
    matrix.index.name = "user_id"
    matrix.columns.name = "module_id"
    return matrix


def add_user_ratings(
    matrix: pd.DataFrame, user_ratings: dict[int, int]
) -> tuple[pd.DataFrame, int]:
    """Добавить нового пользователя и вернуть (новая_матрица, user_id).

    user_ratings: словарь вида {номер_темы: оценка}, например {1: 9, 5: 7}.
    Пользователь может оценивать темы постепенно после прохождения уроков.
    Поэтому допускается любое непустое количество оценок от 1 до N_MODULES.
    Исходная матрица не изменяется.
    """
    if list(matrix.columns) != list(range(1, N_MODULES + 1)):
        raise ValueError(f"Матрица должна содержать столбцы с номерами тем от 1 до {N_MODULES}.")

    if not isinstance(user_ratings, dict) or not 1 <= len(user_ratings) <= N_MODULES:
        raise ValueError("Необходимо указать оценки хотя бы за одну тему.")

    for module_id, rating in user_ratings.items():
        # bool тоже является подклассом int, поэтому исключаем True и False.
        if isinstance(module_id, (bool, np.bool_)) or not isinstance(
            module_id, (int, np.integer)
        ) or not 1 <= module_id <= N_MODULES:
            raise ValueError(f"Некорректный номер темы: {module_id!r}.")

        if isinstance(rating, (bool, np.bool_)) or not isinstance(
            rating, (int, np.integer)
        ) or not MIN_RATING <= rating <= MAX_RATING:
            raise ValueError(f"Оценка темы №{module_id} должна быть целым числом от 1 до 10.")

    # Новый ID не пересекается с идентификаторами предыдущих пользователей.
    new_user_id = int(matrix.index.max()) + 1
    new_row = pd.DataFrame(np.nan, index=[new_user_id], columns=matrix.columns)

    for module_id, rating in user_ratings.items():
        new_row.loc[new_user_id, module_id] = float(rating)

    updated_matrix = pd.concat([matrix, new_row])
    updated_matrix.index.name = "user_id"
    updated_matrix.columns.name = "module_id"
    return updated_matrix, new_user_id
