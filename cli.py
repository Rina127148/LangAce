"""Консольный интерфейс рекомендательной системы для изучения английского.

Меню согласно разделу курсовой работы:
    1. Ввести оценки
    2. Получить рекомендации
    3. Оценить качество модели
    4. Выход

Консольный интерфейс предназначен для самостоятельной проверки
рекомендательного алгоритма. Запуск: python cli.py из корневой
директории проекта.
"""

import textwrap
from typing import Optional

import pandas as pd

from data import add_user_ratings, generate_synthetic_matrix, get_module_catalog
from metrics import evaluate_model
from model import FunkSVD
from recommender import get_recommendations


# Настройки алгоритма задаются в одном месте и используются как для
# предварительного обучения, так и для честной проверки качества.
MODEL_SETTINGS = {
    "k": 3,               # Число скрытых факторов.
    "lr": 0.01,           # Скорость обучения SGD (гамма).
    "reg": 0.03,          # Коэффициент регуляризации (лямбда).
    "n_epochs": 80,       # Количество эпох основного обучения.
    "random_state": 42,   # Фиксированный seed для повторяемых результатов.
}

# Для нового пользователя обновляем только p_u и b_u.
USER_EPOCHS = 100
MIN_USER_RATINGS = 5
MAX_USER_RATINGS = 10
TOP_N = 10


def print_table(headers: list[str], rows: list[tuple], max_widths: list[int]) -> None:
    """Напечатать таблицу с рамкой и переносом длинных названий.

    headers — заголовки колонок; rows — строки с данными;
    max_widths — максимальная ширина каждой колонки в символах.
    Библиотек для оформления таблиц не требуется.
    """
    if not (len(headers) == len(max_widths)):
        raise ValueError("Количество заголовков и ширин столбцов не совпадает.")

    # Преобразуем значения в строки и убираем случайные переводы строк.
    normalized_rows = [
        [str(value).replace("\n", " ") for value in row] for row in rows
    ]
    if any(len(row) != len(headers) for row in normalized_rows):
        raise ValueError("Количество ячеек в строке не совпадает с заголовками.")

    # Ширина не превышает max_widths, а короткие столбцы не растягиваются.
    widths = [
        min(
            max([len(headers[i])] + [len(row[i]) for row in normalized_rows]),
            max_widths[i],
        )
        for i in range(len(headers))
    ]

    def border(left: str, middle: str, right: str) -> str:
        return left + middle.join("─" * (width + 2) for width in widths) + right

    def print_row(cells: list[str]) -> None:
        # Длинные значения выводим на нескольких физических строках.
        wrapped = [
            textwrap.wrap(cell, width=width, break_long_words=True,
                          break_on_hyphens=False) or [""]
            for cell, width in zip(cells, widths)
        ]
        for line_index in range(max(len(lines) for lines in wrapped)):
            parts = [
                (lines[line_index] if line_index < len(lines) else "").ljust(width)
                for lines, width in zip(wrapped, widths)
            ]
            print("│ " + " │ ".join(parts) + " │")

    print(border("┌", "┬", "┐"))
    print_row(headers)
    print(border("├", "┼", "┤"))
    for row in normalized_rows:
        print_row(row)
    print(border("└", "┴", "┘"))


def show_catalog(catalog: pd.DataFrame) -> None:
    """Показать все учебные темы с номерами, которые нужно вводить."""
    print("\nКАТАЛОГ УЧЕБНЫХ МОДУЛЕЙ")
    rows = [
        (int(row.module_id), row.category, row.title)
        for row in catalog.itertuples(index=False)
    ]
    print_table(["№", "Категория", "Тема"], rows, [3, 17, 49])


def prompt_integer(prompt: str, minimum: int, maximum: int) -> Optional[int]:
    """Запрашивать целое число нужного диапазона до корректного ответа.

    Возвращает None, если введён 0 — отмена и возврат в главное меню.
    Слова, пустые строки, дроби и значения вне диапазона не принимаются.
    """
    while True:
        raw = input(prompt).strip()
        try:
            value = int(raw)
        except ValueError:
            print(f"Ошибка: введите целое число от {minimum} до {maximum} (или 0 для отмены).")
            continue

        if value == 0:
            return None
        if not minimum <= value <= maximum:
            print(f"Ошибка: число должно находиться в диапазоне от {minimum} до {maximum}.")
            continue
        return value


def input_user_ratings(catalog: pd.DataFrame) -> Optional[dict[int, int]]:
    """Считать оценки за 5–10 разных модулей с полной проверкой ввода.

    Если пользователь отменил ввод, возвращаем None. Предыдущие успешно
    введённые оценки при этом не изменяются — их замена производится в main().
    """
    show_catalog(catalog)
    print("\nОцените от 5 до 10 уже пройденных тем по шкале от 1 до 10.")
    print("На любом этапе можно ввести 0, чтобы вернуться в главное меню.")

    count = prompt_integer(
        "Сколько тем вы хотите оценить (5–10): ",
        MIN_USER_RATINGS,
        MAX_USER_RATINGS,
    )
    if count is None:
        return None

    available_ids = set(catalog["module_id"].tolist())
    titles = catalog.set_index("module_id")["title"].to_dict()
    ratings = {}

    for number in range(1, count + 1):
        while True:
            module_id = prompt_integer(
                f"\nТема {number}/{count}. Введите номер (1–{len(catalog)}): ",
                1,
                len(catalog),
            )
            if module_id is None:
                return None

            # Проводим отдельную проверку наличия номера в каталоге.
            if module_id not in available_ids:
                print("Ошибка: темы с таким номером нет в каталоге.")
                continue
            if module_id in ratings:
                print("Ошибка: эта тема уже оценена. Выберите другую тему.")
                continue

            print(f"Выбрана тема: {titles[module_id]}")
            rating = prompt_integer("Ваша оценка (1–10): ", 1, 10)
            if rating is None:
                return None

            # Словарь гарантирует отсутствие повторяющихся номеров тем.
            ratings[module_id] = rating
            print(f"Сохранено: тема №{module_id} — {rating}/10")
            break

    # Показываем итог набора оценок перед передачей модели.
    print("\nВВЕДЁННЫЕ ОЦЕНКИ")
    rows = [(module_id, titles[module_id], rating)
            for module_id, rating in ratings.items()]
    print_table(["№", "Тема", "Оценка"], rows, [3, 49, 6])
    return ratings


def show_recommendations(
    model: FunkSVD,
    user_id: Optional[int],
    user_ratings: dict[int, int],
    catalog: pd.DataFrame,
) -> None:
    """Формирование и табличный вывод десяти рекомендованных тем."""
    if user_id is None or not user_ratings:
        print("\nСначала выберите пункт 1 и введите оценки за 5–10 тем.")
        return

    recommendations = get_recommendations(
        model=model,
        user_id=user_id,
        user_ratings=user_ratings,
        catalog=catalog,
        top_n=TOP_N,
    )

    if recommendations.empty:
        print("\nВсе доступные модули уже пройдены. Рекомендаций нет.")
        return

    print("\nРЕКОМЕНДУЕМЫЕ ТЕМЫ ДЛЯ ДАЛЬНЕЙШЕГО ИЗУЧЕНИЯ")
    rows = [
        (
            int(row.module_id),
            row.title,
            f"{row.predicted_rating:.2f}/10",
            row.explanation,
        )
        for row in recommendations.itertuples(index=False)
    ]
    print_table(["№", "Тема", "Прогноз", "Пояснение"],
                rows, [3, 38, 10, 50])
    print(f"Показано рекомендаций: {len(recommendations)}.")
    print("Пояснения основаны на косинусном сходстве скрытых векторов тем.")


def show_metrics(matrix: pd.DataFrame) -> None:
    """Оценить нашу модель, базовую модель и эталонную SVD из Surprise."""
    print("\nОЦЕНКА КАЧЕСТВА МОДЕЛИ")
    print("Разбиение: 80 % известных оценок на обучение, 20 % — на тестирование.")
    print("Обучение и проверка выполняются на синтетических данных.")

    # Важно: тестируем на исходной матрице 120 учащихся, не используя
    # введённые текущим пользователем оценки и не допуская утечки данных.
    result = evaluate_model(matrix, **MODEL_SETTINGS)
    print(f"Оценок всего: {result['n_known']}; "
          f"обучение: {result['n_train']}; тест: {result['n_test']}.")

    rows = [
        ("Наша Funk SVD", f"{result['funk_svd']['rmse']:.4f}",
         f"{result['funk_svd']['mae']:.4f}"),
        ("Базовая (среднее)", f"{result['baseline']['rmse']:.4f}",
         f"{result['baseline']['mae']:.4f}"),
    ]

    if result["surprise"] is not None:
        rows.append(("SVD библиотеки Surprise",
                     f"{result['surprise']['rmse']:.4f}",
                     f"{result['surprise']['mae']:.4f}"))
    else:
        rows.append(("SVD библиотеки Surprise", "—", "—"))

    print_table(["Модель", "RMSE", "MAE"], rows, [27, 8, 8])
    if result["surprise_error"]:
        print(f"Примечание: {result['surprise_error']}")

    # Проверяем два количественных требования раздела 3.5.2.
    target_status = "ВЫПОЛНЕНО" if result["rmse_target_met"] else "НЕ ВЫПОЛНЕНО"
    baseline_status = ("ВЫПОЛНЕНО" if result["better_than_baseline"]
                       else "НЕ ВЫПОЛНЕНО")
    print(f"RMSE нашей модели ≤ 1,5: {target_status}.")
    print(f"RMSE нашей модели ниже базовой: {baseline_status}.")


def main() -> None:
    """Создать данные, обучить общую модель и запустить главное меню."""
    print("=" * 67)
    print("ПЕРСОНАЛИЗАЦИЯ ИЗУЧЕНИЯ АНГЛИЙСКОГО ЯЗЫКА — FUNK SVD")
    print("=" * 67)

    # Данные создаём один раз при запуске. Они одинаковы для всех пунктов меню.
    catalog = get_module_catalog()
    base_matrix = generate_synthetic_matrix(seed=MODEL_SETTINGS["random_state"])

    print(f"Создан каталог: {len(catalog)} учебных тем.")
    print(f"Синтетическая матрица: {base_matrix.shape[0]} пользователей × "
          f"{base_matrix.shape[1]} тем.")
    density = base_matrix.notna().to_numpy().mean() * 100
    print(f"Заполненность матрицы: {density:.1f} %.")

    # Предварительное обучение выполняем только один раз.
    print("Предварительное обучение модели...")
    model = FunkSVD(**MODEL_SETTINGS)
    model.fit(base_matrix)
    print("Модель готова к работе.")

    # До первого выбора пункта 1 новый пользователь ещё не зарегистрирован.
    user_ratings = {}
    user_id = None
    combined_matrix = base_matrix

    while True:
        print("\n" + "=" * 36)
        print("ГЛАВНОЕ МЕНЮ")
        print("1. Ввести оценки")
        print("2. Получить рекомендации")
        print("3. Оценить качество модели")
        print("4. Выход")
        print("=" * 36)
        choice = input("Выберите пункт меню (1–4): ").strip()

        if choice == "1":
            entered = input_user_ratings(catalog)
            if entered is None:
                print("Ввод отменён. Ранее сохранённые оценки не изменены.")
                continue

            # Добавляем нового пользователя в общую матрицу (функция data.py).
            # При повторном вводе заменяем предыдущий набор оценок, а не
            # создаём ещё одного нового пользователя.
            updated_matrix, new_user_id = add_user_ratings(base_matrix, entered)

            # В соответствии с главой 2 фиксируем Q и b_i, обучаем только
            # новый пользовательский вектор p_u и смещение b_u.
            model.fit_user(entered, user_id=new_user_id, n_epochs=USER_EPOCHS)

            # Состояние меняем только после успешной проверки и дообучения.
            combined_matrix = updated_matrix
            user_id = new_user_id
            user_ratings = entered
            print(f"\nОценки сохранены. ID пользователя: {user_id}.")
            print(f"Общая матрица содержит {combined_matrix.shape[0]} пользователей.")
            print("Параметры пользователя дообучены. Можно получать рекомендации.")

        elif choice == "2":
            show_recommendations(model, user_id, user_ratings, catalog)

        elif choice == "3":
            show_metrics(base_matrix)

        elif choice == "4":
            print("Работа программы завершена. До свидания!")
            return

        else:
            print("Ошибка: выберите один из пунктов меню — 1, 2, 3 или 4.")


if __name__ == "__main__":
    # Если консоль закрылась или пользователь нажал Ctrl+C, завершаем
    # программу без длинного сообщения об исключении.
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nРабота программы прервана пользователем.")
