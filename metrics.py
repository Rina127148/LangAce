"""Оценка качества рекомендательной модели Funk SVD.

Задачи модуля по разделам 2.5, 3.4 и 3.5.2 курсовой работы:
1. Разделить только ИЗВЕСТНЫЕ оценки на обучение (80 %) и тест (20 %).
2. Рассчитать RMSE и MAE для собственной Funk SVD.
3. Сравнить результаты с моделью, предсказывающей среднюю оценку.
4. По возможности сравнить результаты с SVD из библиотеки Surprise.

Отсутствующие оценки (NaN) никогда не используются как реальные оценки.
"""

from typing import Optional

import numpy as np
import pandas as pd

from model import FunkSVD


def split_ratings(
    matrix: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Разделить известные оценки на обучающую матрицу и тестовую таблицу.

    Возвращает:
        train_matrix: копия исходной матрицы, где тестовые оценки скрыты (NaN).
        test_ratings: таблица из колонок user_id, module_id, rating.

    По возможности сохраняет не менее одной обучающей оценки для каждого
    пользователя и модуля, встречающихся в исходных данных. Так тест не
    превращается в задачу «холодного старта» для ранее известных объектов.
    """
    if not isinstance(matrix, pd.DataFrame) or matrix.empty:
        raise ValueError("Для разбиения нужна непустая матрица pandas.DataFrame.")
    if not matrix.index.is_unique or not matrix.columns.is_unique:
        raise ValueError("Идентификаторы пользователей и модулей должны быть уникальны.")
    if not np.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test_size должен быть числом между 0 и 1.")

    # Создаём массив оценок. NaN — отсутствие оценки, а не оценка 0.
    values = matrix.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Матрица не должна содержать бесконечные значения.")

    known_mask = ~np.isnan(values)
    positions = np.argwhere(known_mask)  # Пары (номер строки, номер столбца).
    n_known = len(positions)
    n_test = round(n_known * test_size)
    if n_test < 1 or n_test >= n_known:
        raise ValueError("Недостаточно известных оценок для разбиения.")

    known_values = values[known_mask]
    if np.any((known_values < 1) | (known_values > 10)):
        raise ValueError("Все известные оценки должны лежать в диапазоне от 1 до 10.")

    # Сколько известных оценок приходится на каждого пользователя и модуль.
    remaining_users = known_mask.sum(axis=1).copy()
    remaining_modules = known_mask.sum(axis=0).copy()

    rng = np.random.default_rng(random_state)
    test_positions = []

    # Перемешиваем только известные пары и отбираем 20 % для теста.
    for u, i in positions[rng.permutation(n_known)]:
        if len(test_positions) == n_test:
            break

        # Не оставляем пользователя или модуль полностью без обучающих оценок.
        if remaining_users[u] <= 1 or remaining_modules[i] <= 1:
            continue

        test_positions.append((int(u), int(i)))
        remaining_users[u] -= 1
        remaining_modules[i] -= 1

    if len(test_positions) != n_test:
        raise ValueError(
            "Не удалось сформировать тестовую выборку заданного размера, "
            "сохранив обучающие примеры для всех пользователей и модулей."
        )

    # Используем настоящие ID строк и столбцов, а не их позиции в NumPy.
    user_ids = matrix.index.to_numpy()
    module_ids = matrix.columns.to_numpy()
    test_ratings = pd.DataFrame(
        [
            {
                "user_id": user_ids[u],
                "module_id": module_ids[i],
                "rating": float(values[u, i]),
            }
            for u, i in test_positions
        ],
        columns=["user_id", "module_id", "rating"],
    )

    # Исходную матрицу не меняем. Удаляем из обучения ТОЛЬКО тестовые оценки.
    train_matrix = matrix.copy()
    for u, i in test_positions:
        train_matrix.iat[u, i] = np.nan

    return train_matrix, test_ratings


def rmse(actual, predicted) -> float:
    """RMSE = sqrt(mean((истинная оценка - прогноз) ** 2))."""
    true_values, predicted_values = _validate_predictions(actual, predicted)
    return float(np.sqrt(np.mean((true_values - predicted_values) ** 2)))


def mae(actual, predicted) -> float:
    """MAE = mean(abs(истинная оценка - прогноз))."""
    true_values, predicted_values = _validate_predictions(actual, predicted)
    return float(np.mean(np.abs(true_values - predicted_values)))


def _validate_predictions(actual, predicted):
    """Проверить, что массивы оценок корректны и имеют одинаковую длину."""
    true_values = np.asarray(actual, dtype=float).ravel()
    predicted_values = np.asarray(predicted, dtype=float).ravel()

    if len(true_values) == 0 or len(true_values) != len(predicted_values):
        raise ValueError("Списки истинных оценок и прогнозов должны быть непустыми и равными.")
    if not np.isfinite(true_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("Истинные оценки и прогнозы должны быть конечными числами.")
    return true_values, predicted_values


def _evaluate_surprise(
    train_matrix: pd.DataFrame,
    test_ratings: pd.DataFrame,
    k: int,
    lr: float,
    reg: float,
    n_epochs: int,
    random_state: int,
) -> tuple[Optional[dict], Optional[str]]:
    """Обучить эталонный SVD из Surprise на том же разбиении.

    Если библиотека отсутствует или не может быть загружена, возвращает
    (None, описание_причины). Остальная программа продолжает работать.
    """
    try:
        from surprise import Dataset, Reader, SVD
    except (ImportError, ValueError, RuntimeError) as error:
        return None, f"Surprise недоступна: {error}"

    # Surprise работает со списком троек (пользователь, модуль, оценка),
    # а не с матрицей, содержащей NaN. Поэтому берём только известные оценки.
    train_positions = np.argwhere(~np.isnan(train_matrix.to_numpy(dtype=float)))
    train_values = train_matrix.to_numpy(dtype=float)
    user_ids = train_matrix.index.to_numpy()
    module_ids = train_matrix.columns.to_numpy()
    train_ratings = pd.DataFrame(
        {
            "user_id": [str(user_ids[u]) for u, i in train_positions],
            "module_id": [str(module_ids[i]) for u, i in train_positions],
            "rating": [float(train_values[u, i]) for u, i in train_positions],
        }
    )

    try:
        # Явно задаём шкалу оценок от 1 до 10.
        reader = Reader(rating_scale=(1, 10))
        data = Dataset.load_from_df(train_ratings, reader)
        trainset = data.build_full_trainset()

        # Для честного сравнения используем те же основные гиперпараметры.
        reference_model = SVD(
            n_factors=k,
            n_epochs=n_epochs,
            lr_all=lr,
            reg_all=reg,
            random_state=random_state,
        )
        reference_model.fit(trainset)

        # Surprise принимает строковые идентификаторы: и в train, и в test.
        predictions = [
            reference_model.predict(str(u), str(i)).est
            for u, i, _ in test_ratings.itertuples(index=False, name=None)
        ]
    except Exception as error:
        # Не прерываем оценку собственной модели при проблемах с Surprise.
        return None, f"Не удалось выполнить сравнение с Surprise: {error}"

    actual = test_ratings["rating"].to_numpy(dtype=float)
    return {"rmse": rmse(actual, predictions), "mae": mae(actual, predictions)}, None


def evaluate_model(
    matrix: pd.DataFrame,
    k: int = 3,
    lr: float = 0.01,
    reg: float = 0.03,
    n_epochs: int = 80,
    random_state: int = 42,
) -> dict:
    """Выполнить полную оценку качества на одном разбиении 80/20.

    Возвращает словарь с результатами оценки качества модели:
        n_known, n_train, n_test — количество известных оценок;
        funk_svd, baseline, surprise — словари с RMSE и MAE;
        surprise_error — причина отсутствия сравнения (или None);
        rmse_target_met — выполняется ли требование RMSE <= 1.5;
        better_than_baseline — лучше ли Funk SVD среднего значения.
    """
    train_matrix, test_ratings = split_ratings(
        matrix, test_size=0.20, random_state=random_state
    )

    # Обучаем собственную модель только на 80 % известных оценок.
    model = FunkSVD(
        k=k, lr=lr, reg=reg, n_epochs=n_epochs, random_state=random_state
    )
    model.fit(train_matrix)

    actual = test_ratings["rating"].to_numpy(dtype=float)

    # Прогнозы для оставшихся 20 % оценок, которые модель не видела.
    # Ограничение прогнозируемых оценок диапазоном от 1 до 10.
    predicted = np.array(
        [
            np.clip(model.predict(u, i), 1.0, 10.0)
            for u, i, _ in test_ratings.itertuples(index=False, name=None)
        ],
        dtype=float,
    )
    own_metrics = {"rmse": rmse(actual, predicted), "mae": mae(actual, predicted)}

    # Простая базовая модель выдаёт одно среднее обучающих оценок для всех.
    # Тестовые оценки в это среднее не входят.
    mean_rating = float(np.nanmean(train_matrix.to_numpy(dtype=float)))
    baseline_predictions = np.full(len(actual), mean_rating, dtype=float)
    baseline_metrics = {
        "rmse": rmse(actual, baseline_predictions),
        "mae": mae(actual, baseline_predictions),
    }

    surprise_metrics, surprise_error = _evaluate_surprise(
        train_matrix, test_ratings, k, lr, reg, n_epochs, random_state
    )

    n_test = len(test_ratings)
    n_train = int(train_matrix.notna().sum().sum())
    return {
        "n_known": n_train + n_test,
        "n_train": n_train,
        "n_test": n_test,
        "funk_svd": own_metrics,
        "baseline": baseline_metrics,
        "surprise": surprise_metrics,
        "surprise_error": surprise_error,
        "rmse_target_met": own_metrics["rmse"] <= 1.5,
        "better_than_baseline": own_metrics["rmse"] < baseline_metrics["rmse"],
    }
