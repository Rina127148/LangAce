"""Модель Funk SVD для предсказания оценок учебных модулей.

Используется факторизация со смещениями из главы 2 курсовой работы:
    r_hat(u, i) = mu + b_u + b_i + p_u^T q_i.

Обучение выполняется методом стохастического градиентного спуска (SGD)
только по известным оценкам. Для нового пользователя обучаются только
его вектор p_u и смещение b_u; параметры учебных модулей не меняются.
"""

import numpy as np
import pandas as pd


class FunkSVD:
    """Funk SVD со смещениями пользователей и учебных модулей.

    Параметры:
        k: число скрытых факторов.
        lr: скорость обучения (гамма в формулах главы 2).
        reg: коэффициент регуляризации (лямбда).
        n_epochs: число проходов по обучающим оценкам.
        random_state: начальное значение генератора случайных чисел.

    Входная матрица: строки — пользователи, столбцы — номера тем.
    Неизвестные оценки представлены значениями NaN.
    """

    def __init__(
        self,
        k: int = 3,
        lr: float = 0.01,
        reg: float = 0.03,
        n_epochs: int = 80,
        random_state: int = 42,
    ):
        # Проверяем настройки до начала вычислений.
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k должно быть положительным целым числом.")
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr должно быть положительным конечным числом.")
        if not np.isfinite(reg) or reg < 0:
            raise ValueError("reg должно быть неотрицательным конечным числом.")
        if not isinstance(n_epochs, int) or isinstance(n_epochs, bool) or n_epochs < 1:
            raise ValueError("n_epochs должно быть положительным целым числом.")

        self.k = k
        self.lr = float(lr)
        self.reg = float(reg)
        self.n_epochs = n_epochs
        self.random_state = random_state

        # Параметры, которые будут рассчитаны методом fit().
        self.mu = None       # Средняя известная оценка.
        self.P = None        # Векторы пользователей: n_users × k.
        self.Q = None        # Векторы модулей: n_modules × k.
        self.b_u = None      # Смещения пользователей: n_users.
        self.b_i = None      # Смещения модулей: n_modules.

        # Сопоставление внешних ID с позициями в массивах NumPy.
        self.user_to_index = {}
        self.module_to_index = {}

        # Параметры новых пользователей, не входивших в обучающую матрицу.
        # Формат: {user_id: (вектор_p, смещение_b)}.
        self.new_users = {}

    def fit(self, ratings: pd.DataFrame):
        """Обучить модель на известных оценках исходных пользователей.

        ratings — таблица, возвращаемая generate_synthetic_matrix() из data.py.
        Строки: user_id, столбцы: module_id (от 1 до N_MODULES).
        Возвращает self, чтобы можно было написать model = FunkSVD().fit(matrix).
        """
        if not isinstance(ratings, pd.DataFrame):
            raise TypeError("Для обучения требуется матрица pandas.DataFrame.")
        if ratings.empty:
            raise ValueError("Матрица оценок не должна быть пустой.")
        if not ratings.index.is_unique or not ratings.columns.is_unique:
            raise ValueError("Идентификаторы пользователей и модулей должны быть уникальны.")

        # Преобразуем таблицу в числовой массив, сохраняя NaN для пропусков.
        matrix = ratings.to_numpy(dtype=float)
        if np.isinf(matrix).any():
            raise ValueError("Матрица не должна содержать бесконечные значения.")

        # Определяем позиции всех известных оценок (NaN не учитываем).
        observed = np.argwhere(~np.isnan(matrix))
        if len(observed) == 0:
            raise ValueError("В матрице должна быть хотя бы одна известная оценка.")
        values = matrix[observed[:, 0], observed[:, 1]]
        if np.any((values < 1) | (values > 10)):
            raise ValueError("Известные оценки должны находиться в диапазоне [1, 10].")

        n_users, n_modules = matrix.shape
        self.user_to_index = {
            user_id: position for position, user_id in enumerate(ratings.index)
        }
        self.module_to_index = {
            module_id: position for position, module_id in enumerate(ratings.columns)
        }

        # μ вычисляется ТОЛЬКО по известным обучающим оценкам.
        self.mu = float(np.mean(values))

        # Начальные скрытые векторы — небольшие случайные числа.
        rng = np.random.default_rng(self.random_state)
        self.P = rng.normal(0.0, 0.1, size=(n_users, self.k))
        self.Q = rng.normal(0.0, 0.1, size=(n_modules, self.k))

        # Начальные смещения всех пользователей и модулей равны нулю.
        self.b_u = np.zeros(n_users, dtype=float)
        self.b_i = np.zeros(n_modules, dtype=float)
        self.new_users = {}  # Повторный fit() начинает обучение заново.

        # Каждая эпоха проходит все известные оценки в случайном порядке.
        for _ in range(self.n_epochs):
            for index in rng.permutation(len(observed)):
                u, i = observed[index]
                rating = matrix[u, i]

                # Прогноз: r_hat = μ + b_u + b_i + p_u^T q_i.
                prediction = (
                    self.mu
                    + self.b_u[u]
                    + self.b_i[i]
                    + np.dot(self.P[u], self.Q[i])
                )
                error = rating - prediction

                # Сохраняем старые векторы: оба градиента должны
                # вычисляться по параметрам ДО текущего обновления SGD.
                old_p = self.P[u].copy()
                old_q = self.Q[i].copy()

                # Обновляем смещения с L2-регуляризацией.
                self.b_u[u] += self.lr * (error - self.reg * self.b_u[u])
                self.b_i[i] += self.lr * (error - self.reg * self.b_i[i])

                # Обновляем скрытые векторы пользователя и модуля.
                self.P[u] += self.lr * (error * old_q - self.reg * old_p)
                self.Q[i] += self.lr * (error * old_p - self.reg * old_q)

        return self

    def _get_user_parameters(self, user_id):
        """Найти скрытый вектор и смещение обычного или нового пользователя."""
        if self.P is None:
            raise RuntimeError("Сначала необходимо обучить модель методом fit().")

        # Для нового пользователя используются отдельно дообученные параметры.
        if user_id in self.new_users:
            return self.new_users[user_id]

        if user_id not in self.user_to_index:
            raise ValueError(f"Пользователь с ID {user_id} не найден.")

        index = self.user_to_index[user_id]
        return self.P[index], float(self.b_u[index])

    def predict(self, user_id: int, module_id: int) -> float:
        """Предсказать оценку пользователя за указанный учебный модуль.

        ID соответствуют индексам исходной таблицы: например, 0 и 1.
        Метод возвращает результат формулы без обрезки; ограничение [1, 10]
        будет применяться при формировании рекомендаций в recommender.py.
        """
        p, bias = self._get_user_parameters(user_id)
        if module_id not in self.module_to_index:
            raise ValueError(f"Учебный модуль с номером {module_id} не найден.")

        i = self.module_to_index[module_id]
        return float(self.mu + bias + self.b_i[i] + np.dot(p, self.Q[i]))

    def predict_all(self, user_id: int) -> dict:
        """Вернуть прогнозы для всех модулей в виде {module_id: оценка}."""
        p, bias = self._get_user_parameters(user_id)
        # Q @ p — вектор скалярных произведений со всеми модулями сразу.
        predictions = self.mu + bias + self.b_i + self.Q @ p
        return {
            module_id: float(predictions[i])
            for module_id, i in self.module_to_index.items()
        }

    def fit_user(
        self,
        user_ratings: dict[int, int],
        user_id: int = None,
        n_epochs: int = 100,
    ) -> int:
        """Быстро дообучить нового пользователя, не меняя параметры модулей.

        user_ratings: {номер_темы: оценка}; допускается одна и более тем.
        user_id: ID нового пользователя (например, полученный из data.py).
        n_epochs: число эпох дообучения нового пользователя.
        Возвращает ID, по которому можно вызывать predict() и predict_all().
        """
        if self.Q is None:
            raise RuntimeError("Перед fit_user() необходимо вызвать fit().")
        if not isinstance(user_ratings, dict) or not user_ratings:
            raise ValueError("Для дообучения профиля нужна хотя бы одна оценка.")
        if not isinstance(n_epochs, int) or isinstance(n_epochs, bool) or n_epochs < 1:
            raise ValueError("n_epochs должно быть положительным целым числом.")

        for module_id, rating in user_ratings.items():
            if module_id not in self.module_to_index:
                raise ValueError(f"Учебный модуль с номером {module_id} не найден.")
            if (isinstance(rating, (bool, np.bool_))
                    or not isinstance(rating, (int, np.integer))
                    or not 1 <= rating <= 10):
                raise ValueError(f"Оценка темы №{module_id} должна быть целой от 1 до 10.")

        # При отсутствии ID назначаем следующий свободный целочисленный ID.
        if user_id is None:
            known_ids = list(self.user_to_index) + list(self.new_users)
            user_id = max(known_ids) + 1
        if user_id in self.user_to_index:
            raise ValueError("Этот пользователь уже присутствует в обучающей матрице.")

        # Новый вектор начинаем с нулей: сведения о предпочтениях пока отсутствуют.
        p = np.zeros(self.k, dtype=float)
        bias = 0.0

        # Перемешиваем оценки на каждой эпохе, как при основном обучении.
        examples = [(self.module_to_index[i], float(r)) for i, r in user_ratings.items()]
        rng = np.random.default_rng(self.random_state)
        for _ in range(n_epochs):
            for position in rng.permutation(len(examples)):
                i, rating = examples[position]
                q = self.Q[i]  # Только читаем вектор модуля; НЕ изменяем его.
                prediction = self.mu + bias + self.b_i[i] + np.dot(p, q)
                error = rating - prediction

                # Обновляются исключительно b_u и p_u нового пользователя.
                bias += self.lr * (error - self.reg * bias)
                p += self.lr * (error * q - self.reg * p)

        self.new_users[user_id] = (p, bias)
        return user_id
