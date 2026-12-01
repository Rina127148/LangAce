"""Формирование рекомендаций учебных тем по обученной модели Funk SVD.

Модуль решает три задачи:
1. Исключает темы, которые пользователь уже оценил.
2. Отбирает до 10 тем с наибольшими предсказанными оценками.
3. Для каждой темы ищет наиболее похожую пройденную тему по
   косинусному сходству скрытых векторов q_i и q_j.

Предсказания ограничиваются шкалой от 1 до 10.
"""

import numpy as np
import pandas as pd

from model import FunkSVD


# Высокой считаем оценку не ниже 7 из 10.
# В первую очередь объясняем рекомендации через понравившиеся темы.
MIN_LIKED_RATING = 7

# Названия столбцов результирующей таблицы рекомендаций.
RESULT_COLUMNS = ["module_id", "title", "predicted_rating", "explanation"]


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Вычислить косинусное сходство двух скрытых векторов.

    Формула из раздела 2.7:
        sim(i, j) = (q_i · q_j) / (||q_i|| * ||q_j||).

    Если один из векторов нулевой, возвращаем 0, чтобы не делить на ноль.
    """
    norm_first = np.linalg.norm(first)
    norm_second = np.linalg.norm(second)

    if norm_first == 0 or norm_second == 0:
        return 0.0

    similarity = np.dot(first, second) / (norm_first * norm_second)
    # Защищаемся от небольших ошибок округления за пределами [-1; 1].
    return float(np.clip(similarity, -1.0, 1.0))


def find_similar_completed_module(
    model: FunkSVD,
    module_id: int,
    completed_ids: list[int],
) -> int:
    """Найти ID пройденной темы, наиболее похожей на предлагаемую.

    Сравниваются только векторы модулей из обученной матрицы Q.
    Векторы пользователей при вычислении сходства не используются.
    """
    if not completed_ids:
        raise ValueError("Нет пройденных тем для объяснения рекомендации.")

    # Преобразование идентификатора модуля в индекс строки матрицы Q.
    target_index = model.module_to_index[module_id]
    target_vector = model.Q[target_index]

    # Ищем максимум косинусного сходства среди пройденных тем.
    best_id = completed_ids[0]
    best_similarity = -float("inf")

    for completed_id in completed_ids:
        completed_index = model.module_to_index[completed_id]
        completed_vector = model.Q[completed_index]
        similarity = cosine_similarity(target_vector, completed_vector)

        if similarity > best_similarity:
            best_similarity = similarity
            best_id = completed_id

    return best_id


def get_recommendations(
    model: FunkSVD,
    user_id: int,
    user_ratings: dict[int, int],
    catalog: pd.DataFrame,
    top_n: int = 10,
    completed_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Получить топ-N непройденных тем с оценками и пояснениями.

    Параметры:
        model: предварительно обученный объект FunkSVD.
        user_id: ID нового пользователя, возвращённый model.fit_user().
        user_ratings: словарь {номер_пройденной_темы: оценка}.
        catalog: таблица из data.get_module_catalog().
        top_n: число рекомендаций от 1 до 10 (по умолчанию 10).
        completed_ids: множество идентификаторов пройденных модулей, исключаемых из списка рекомендаций.

    Возвращает DataFrame с колонками:
        module_id, title, predicted_rating, explanation.
    """
    if not isinstance(top_n, int) or isinstance(top_n, bool) or not 1 <= top_n <= 10:
        raise ValueError("Количество рекомендаций должно быть целым числом от 1 до 10.")
    if not isinstance(user_ratings, dict) or not user_ratings:
        raise ValueError("Сначала необходимо ввести оценки пройденных тем.")
    if not isinstance(catalog, pd.DataFrame) or not {"module_id", "title"}.issubset(catalog):
        raise ValueError("Каталог должен содержать столбцы module_id и title.")
    if catalog["module_id"].duplicated().any():
        raise ValueError("В каталоге обнаружены повторяющиеся номера тем.")

    # Словарь с названиями тем; идентификаторы совпадают с data.py.
    titles = catalog.set_index("module_id")["title"].to_dict()
    rated_ids = set(user_ratings)
    # Объединяем оценённые и пройденные модули.
    # Эти темы не должны попадать в рекомендации.
    excluded_ids = rated_ids | set(completed_ids or ())

    for module_id, rating in user_ratings.items():
        if module_id not in titles or module_id not in model.module_to_index:
            raise ValueError(f"Неизвестный номер пройденной темы: {module_id}.")
        if (isinstance(rating, (bool, np.bool_))
                or not isinstance(rating, (int, np.integer))
                or not 1 <= rating <= 10):
            raise ValueError(f"Оценка темы №{module_id} должна быть целой от 1 до 10.")

    # Возвращает прогнозы всех тем, используя p_u и b_u нового пользователя.
    # Если fit() или fit_user() ещё не вызваны, model.py сообщит об ошибке.
    predictions = model.predict_all(user_id)

    # Убираем пройденные темы, ограничиваем прогнозы шкалой [1, 10].
    candidates = []
    for module_id, predicted_rating in predictions.items():
        if module_id in excluded_ids or module_id not in titles:
            continue
        if not np.isfinite(predicted_rating):
            raise ValueError(f"Для темы №{module_id} модель вернула некорректный прогноз.")

        candidates.append((module_id, float(np.clip(predicted_rating, 1, 10))))

    # Сортируем по убыванию прогнозов. При равных оценках — по номеру темы.
    candidates.sort(key=lambda item: (-item[1], item[0]))
    best_candidates = candidates[:top_n]

    # Глава 2 предлагает выбирать для объяснения высоко оценённые темы.
    liked_ids = [module_id for module_id, rating in user_ratings.items()
                 if rating >= MIN_LIKED_RATING]
    # Если оценок 7–10 не было, сравниваем со всеми пройденными темами.
    completed_for_explanation = liked_ids or list(user_ratings)

    result = []
    for module_id, predicted_rating in best_candidates:
        similar_id = find_similar_completed_module(
            model, module_id, completed_for_explanation
        )
        explanation = f"Этот модуль похож на «{titles[similar_id]}»"
        result.append({
            "module_id": module_id,
            "title": titles[module_id],
            "predicted_rating": predicted_rating,
            "explanation": explanation,
        })

    # Даже если непройденных тем нет, возвращаем таблицу с нужными колонками.
    return pd.DataFrame(result, columns=RESULT_COLUMNS)
