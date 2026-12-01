import json
from pathlib import Path
import base64
import random

from copy import deepcopy

from database import (
    init_db,
    save_module_rating,
    load_ratings,
    complete_module,
    load_progress,
    uncomplete_module,
    load_quiz_summary,
    load_test_summary,
    load_activity,
    reset_learning_progress
)

import pandas as pd
import plotly.express as px

from metrics import evaluate_model

import streamlit as st

# Подключение модулей рекомендательной системы.

from data import (
    generate_synthetic_matrix,
    get_module_catalog,
    add_user_ratings
)

from model import FunkSVD

from cli import MODEL_SETTINGS, USER_EPOCHS, TOP_N
from recommender import get_recommendations

from html import escape

from database import DATABASE_ERRORS
from config import get_setting

from auth import (
    init_auth_db,
    change_password,
    change_name,
    save_avatar,
    delete_account,
    save_theme
)

from browser_session_store import (
    init_browser_sessions, create_browser_session,
    load_browser_session, revoke_browser_session, token_digest,
)
from browser_session_ui import COOKIE_NAME, queue_cookie, finish_cookie, clear_login_state

from auth_ui import show_auth

# Модули системы тестирования.
from quiz_storage import (
    init_quiz_db,
    start_attempt,
    latest_attempt,
    latest_attempt_statuses
)
from quiz_page import render_active_attempt
from quiz_results import render_attempt_result
from lesson_ui import render_theory

# Настройки веб-приложения.
st.set_page_config(
    page_title="LangAce",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Подключаем CSS как HTML, а не Markdown: блоки только со стилями
# Streamlit отправляет в служебный контейнер без пустых строк на странице.
def load_responsive_styles(theme="light"):
    root = Path(__file__).resolve().parent
    files = ["style.css"]
    if theme == "dark":
        files.append("dark.css")
    files.append("responsive.css")
    css = "\n".join((root / name).read_text(encoding="utf-8") for name in files)
    st.html(f'<style id="langace-layout-v3">{css}</style>')


# Генерация и кэширование исходных данных.
# Матрица не создаётся заново при каждом нажатии кнопки.
@st.cache_data
def load_data():
    catalog = get_module_catalog()

    matrix = generate_synthetic_matrix(
        seed=MODEL_SETTINGS["random_state"]
    )

    return catalog, matrix


# Получаем каталог и матрицу оценок.
catalog, base_matrix = load_data()


# ========================================
# АВТОРИЗАЦИЯ И ПРОВЕРКА СЕАНСА
# ========================================

# Подготавливаем схему один раз на процесс Streamlit, а не при каждом клике.
# Кэш содержит только признак успешной инициализации, никаких данных аккаунтов.
@st.cache_resource(show_spinner=False)
def prepare_database(catalog, database_url):
    init_db(catalog)
    init_auth_db()
    init_quiz_db()
    init_browser_sessions()
    return True


try:
    prepare_database(catalog, get_setting("DATABASE_URL", ""))

except DATABASE_ERRORS:

    st.error("Не удалось подключиться к базе данных.")

    st.stop()


# Единое место для формы входа и служебного компонента cookies.
# При rerun Streamlit заменяет содержимое этого места, а не добавляет
# новую карточку рядом с ещё не удалённой карточкой предыдущего прохода.
auth_stage = st.empty()


def finish_cookie_in_stage():
    """Отображает компонент cookies в том же месте, что и форму входа."""
    with auth_stage.container():
        reply = finish_cookie()
    # Если компонент вызвал st.stop(), код продолжится на следующем rerun.
    # После ответа освобождаем место для следующего экрана.
    auth_stage.empty()
    return reply


# Cookie уже приходит на сервер вместе с первым запросом браузера.
# При F5 не требуется отдельный обмен с JavaScript и повторный запуск страницы.
# Доверяем не самой cookie, а проверке её токена в базе данных.
restored = None
try:
    if not st.session_state.get("browser_restore_done"):
        token = st.context.cookies.get(COOKIE_NAME)
        restored = load_browser_session(token, include_ratings=True)
        st.session_state.browser_restore_done = True
        if restored is not None:
            st.session_state.auth_user = restored[0]
            st.session_state.browser_token = token
        elif token_digest(token) is not None:
            queue_cookie("clear")

    # Запись/удаление cookie по-прежнему подтверждаются браузером.
    # После подтверждения продолжаем текущий проход, не запускаем лишний rerun.
    if st.session_state.get("browser_cookie_operation"):
        reply = finish_cookie_in_stage()
        if reply and reply["action"] == "set" and not reply["ok"]:
            st.session_state.browser_cookie_warning = True

    auth_user = st.session_state.get("auth_user")
    if auth_user is not None:
        token = st.session_state.get("browser_token")
        if token is None:
            created = create_browser_session(auth_user["user_id"], auth_user["session_version"])
            if created is None:
                clear_login_state(("warning", "Сеанс завершён. Войдите повторно."))
                st.rerun()
            token, expires = created
            st.session_state.browser_token = token
            queue_cookie("set", token, expires)
            reply = finish_cookie_in_stage()
            if reply and not reply["ok"]:
                st.session_state.browser_cookie_warning = True

        # Если вход только что восстановлен, запрос уже выполнен в этом проходе.
        # На каждом следующем действии снова проверяем токен и версию сеанса.
        # Сеансы и данные пользователей не помещаем в общий кэш.
        if restored is None:
            restored = load_browser_session(
                token, include_ratings=not st.session_state.get("profile_loaded")
            )
        if restored is None:
            clear_login_state(("warning", "Сеанс завершён. Войдите повторно."))
            st.rerun()
        auth_user, session_profile = restored
        st.session_state.auth_user = auth_user
except DATABASE_ERRORS:
    st.error("Не удалось проверить сеанс. Попробуйте обновить страницу.")
    st.stop()


# Если пользователь не авторизован,
# показываем только интерфейс входа.
if auth_user is None:

    load_responsive_styles()
    # Все элементы страницы входа заменяются одним блоком.
    with auth_stage.container():
        show_auth()

    # Останавливаем выполнение остального приложения.
    st.stop()


if st.session_state.pop("browser_cookie_warning", False):
    st.warning("Браузер не сохранил вход. После обновления потребуется пароль.")
if st.session_state.pop("browser_logout_error", False):
    st.error("Не удалось завершить сеанс. Проверьте подключение и повторите выход.")

# Идентификатор аккаунта в базе данных.
profile_id = auth_user["user_id"]


# ========================================
# ЗАГРУЗКА ТЕМЫ ПОЛЬЗОВАТЕЛЯ
# ========================================

# Получаем индивидуальные настройки оформления.
current_theme = session_profile["theme"]

# Загружаем базовые стили, выбранную тему и адаптацию в одном порядке.
load_responsive_styles(current_theme)


# ========================================
# ОФОРМЛЕНИЕ ГРАФИКОВ
# ========================================

def show_theme_chart(figure, **kwargs):
    """Отображение графика с учётом выбранной темы."""

    if current_theme == "dark":

        # Создаём копию, чтобы не изменять
        # исходный график.
        figure = deepcopy(figure)

        # Настраиваем тёмное оформление.
        figure.update_layout(
            template="plotly_dark",
            paper_bgcolor="#28283D",
            plot_bgcolor="#28283D",
            font=dict(
                color="#F1EFF9"
            )
        )

        # Используем оформление Plotly.
        kwargs["theme"] = None

    st.plotly_chart(
        figure,
        **kwargs
    )


# Загружаем аватарку текущего пользователя.
avatar_data = session_profile["avatar"]

if avatar_data is not None:

    avatar_base64 = base64.b64encode(
        avatar_data
    ).decode("ascii")

    avatar_html = (
        f'<img src="data:image/png;base64,{avatar_base64}" '
        'alt="Аватар профиля" '
        'style="width:100%;height:100%;'
        'object-fit:cover;border-radius:50%;">'
    )

else:

    # Стандартный значок пользователя.
    avatar_html = (
        '<svg width="60%" height="60%" '
        'viewBox="0 0 24 24" fill="none" '
        'stroke="#263B64" stroke-width="1.5">'
        '<circle cx="12" cy="7" r="4"/>'
        '<path d="M4 22v-2a8 8 0 0 1 16 0v2"/>'
        '</svg>'
    )


# При смене аккаунта удаляем данные старого профиля.
if st.session_state.get("active_profile_id") != profile_id:

    for state_key in (
        "model",
        "profile_loaded",
        "user_ratings",
        "user_id",
        "active_lesson",
        "active_test_card",
        "navigation_page",
        "mobile_navigation_page"
    ):

        st.session_state.pop(state_key, None)

    st.session_state.active_profile_id = profile_id


# Загрузка теоретических материалов для тем 1–49.
@st.cache_data
def load_theory():
    # Определяем путь к файлу относительно папки проекта.
    theory_path = Path(__file__).resolve().parent / "content" / "theory.json"

    # Загружаем содержимое JSON-файла.
    with theory_path.open("r", encoding="utf-8") as file:
        theory = json.load(file)

    return theory


# Загружаем теорию в приложение.
theory_data = load_theory()
# Теоретические материалы модулей 1–49 загружаются из theory.json.
lessons = theory_data

# Загрузка банка заданий для учебных тем 1–49.
@st.cache_data
def load_questions():
    questions_path = (
        Path(__file__).resolve().parent
        / "content"
        / "questions.json"
    )

    with questions_path.open("r", encoding="utf-8") as file:
        return json.load(file)


# Загрузка заданий по аудированию для тем 50–53.
@st.cache_data
def load_listening():
    listening_path = (
        Path(__file__).resolve().parent
        / "content"
        / "listening.json"
    )

    with listening_path.open("r", encoding="utf-8") as file:
        return json.load(file)


# Загружаем банки заданий.
questions_data = load_questions()
listening_data = load_listening()

# Определяем путь к папке с учебными материалами.
CONTENT_DIR = Path(__file__).resolve().parent / "content"

# Обучаем исходную модель на синтетической матрице один раз на процесс.
# cache_data возвращает отдельную копию: персональные векторы разных
# пользователей не пересекаются и не попадают в общий кэш.
@st.cache_data(show_spinner=False, max_entries=2)
def load_base_model(matrix, settings):
    base_model = FunkSVD(**settings)
    base_model.fit(matrix)
    return base_model


if "model" not in st.session_state:
    with st.spinner("Подготавливаем персональные рекомендации..."):
        st.session_state.model = load_base_model(base_matrix, MODEL_SETTINGS)


# Получаем обученную модель.
model = st.session_state.model


# Загрузка пользовательского профиля из базы данных.
# Выполняется один раз при открытии нового сеанса.
if "profile_loaded" not in st.session_state:

    try:

        # Загружаем ранее сохранённые оценки.
        saved_ratings = session_profile.get("ratings")
        if saved_ratings is None:
            saved_ratings = load_ratings(profile_id=profile_id)

        # Если пользователь уже выставлял оценки,
        # восстанавливаем его персональный профиль.
        if saved_ratings:

            updated_matrix, user_id = add_user_ratings(
                base_matrix,
                saved_ratings
            )

            model.fit_user(
                user_ratings=saved_ratings,
                user_id=user_id,
                n_epochs=USER_EPOCHS
            )

            st.session_state.user_id = user_id

        else:

            # Новый пользователь без оценок.
            st.session_state.user_id = None

        # Сохраняем загруженные оценки в текущем сеансе.
        st.session_state.user_ratings = saved_ratings

        st.session_state.profile_loaded = True

    except (ValueError, *DATABASE_ERRORS) as error:

        st.error(
            f"Ошибка загрузки профиля: {error}"
        )

        st.stop()


# Вычисляем реальные характеристики исходных данных.
n_users = base_matrix.shape[0]
n_modules = base_matrix.shape[1]

known_ratings = int(
    base_matrix.notna().sum().sum()
)

density = (
    base_matrix.notna().to_numpy().mean() * 100
)


# ========================================
# СИСТЕМА ТЕСТИРОВАНИЯ
# ========================================

def _build_test_questions(kind, module_id=None):
    """Подготавливает независимую копию банка вопросов для новой попытки."""

    if kind == "lesson":
        source = questions_data.get(str(module_id), [])
        selected_questions = deepcopy(source)

    elif kind == "listening":
        listening_module = listening_data.get(str(module_id), {})
        selected_questions = deepcopy(
            listening_module.get("questions", [])
        )

    elif kind == "control":
        # Формирование общего банка заданий тематических модулей.
        # Контрольный тест формируется случайной выборкой из общего банка.
        all_questions = [
            deepcopy(question)
            for topic_questions in questions_data.values()
            for question in topic_questions
        ]

        if len(all_questions) < 20:
            raise ValueError(
                "В общем банке недостаточно заданий для контрольного теста."
            )

        # Выбираем 20 разных заданий без повторений.
        selected_questions = random.sample(all_questions, k=20)

    else:
        raise ValueError("Неизвестный тип тестирования.")

    if not selected_questions:
        raise ValueError("Для выбранного теста не найдены вопросы.")

    # Перемешиваем порядок вопросов только в новой попытке.
    random.shuffle(selected_questions)

    # Нумерация соответствует фактическому порядку прохождения.
    for number, question in enumerate(selected_questions, start=1):
        question["number"] = number

    return selected_questions


def _get_listening_audio_path(module_id):
    """Ищет аудиофайл по пути, указанному в listening.json."""

    listening_module = listening_data.get(str(module_id), {})
    audio_file = listening_module.get("audio_file")

    if not audio_file:
        return None

    relative_path = Path(audio_file)

    # Поддерживаем оба распространённых расположения:
    # content/audio/... и audio/... относительно корня проекта.
    candidates = (
        CONTENT_DIR / relative_path,
        Path(__file__).resolve().parent / relative_path
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return None


def _render_listening_audio(module_id):
    """Отображает аудиозапись и сведения об источнике."""

    listening_module = listening_data.get(str(module_id), {})
    audio_path = _get_listening_audio_path(module_id)

    if audio_path is None:
        expected_file = listening_module.get(
            "audio_file",
            "путь не указан"
        )

        st.warning(
            f"Аудиофайл не найден: `{expected_file}`."
        )
        return False

    # Передаём содержимое файла непосредственно в аудиоплеер.
    audio_bytes = audio_path.read_bytes()

    st.audio(
        audio_bytes,
        format="audio/mp3"
    )

    st.caption(
        "Источник: [Communication Beginnings]"
        "(https://pdxscholar.library.pdx.edu/pdxopen/18/). "
        "Della Jean Abrahams. "
        "[CC BY-NC 4.0]"
        "(https://creativecommons.org/licenses/by-nc/4.0/). "
        "Аудиоматериалы адаптированы для LangAce."
    )

    return True


def render_module_rating(module_id, profile_id):
    """Предложить оценить завершённую тему и сохранить оценку для Funk SVD."""

    module_id = int(module_id)
    saved_rating = st.session_state.user_ratings.get(module_id)
    message_key = f"module_rating_message_{module_id}"
    saved_message = st.session_state.pop(message_key, None)
    module_title = catalog.loc[
        catalog["module_id"] == module_id, "title"
    ].iloc[0]

    st.divider()
    st.subheader("Оцените пройденную тему")
    st.write(
        f"Насколько вам понравился урок «{module_title}»? "
        "Эта оценка отражает ваши предпочтения и используется для "
        "персональных рекомендаций. Она не зависит от результата теста."
    )

    if saved_message:
        st.success(saved_message)
    elif saved_rating is not None:
        st.success(f"Ваша сохранённая оценка этой темы: {saved_rating}/10.")

    with st.form(f"module_rating_form_{profile_id}_{module_id}"):
        selected_rating = st.slider(
            "Ваша оценка темы",
            min_value=1,
            max_value=10,
            value=int(saved_rating) if saved_rating is not None else 8,
            step=1,
            help="1 — совсем не понравилась, 10 — очень понравилась.",
            key=f"module_rating_value_{profile_id}_{module_id}",
        )
        submitted = st.form_submit_button(
            "Сохранить оценку",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            # Собираем все оценки пользователя: новая оценка не стирает старые.
            updated_ratings = dict(st.session_state.user_ratings)
            updated_ratings[module_id] = int(selected_rating)
            updated_ratings = dict(sorted(updated_ratings.items()))

            # Новый пользовательский ID одинаков при каждом пересчёте профиля.
            _, personal_user_id = add_user_ratings(
                base_matrix,
                updated_ratings,
            )

            # Дообучаем копию модели по всем накопленным оценкам.
            # Векторы учебных модулей Q при этом остаются фиксированными.
            updated_model = deepcopy(st.session_state.model)
            updated_model.fit_user(
                user_ratings=updated_ratings,
                user_id=personal_user_id,
                n_epochs=USER_EPOCHS,
            )

            # Сохраняем только личную оценку темы. Процент теста хранится
            # в таблицах попыток тестирования и здесь не изменяется.
            save_module_rating(
                module_id=module_id,
                rating=int(selected_rating),
                profile_id=profile_id,
            )

            st.session_state.model = updated_model
            st.session_state.user_ratings = updated_ratings
            st.session_state.user_id = personal_user_id

            st.session_state[message_key] = (
                "Оценка сохранена. Персональный профиль обновлён."
            )
            st.rerun()

        except (ValueError, *DATABASE_ERRORS) as error:
            st.error(f"Не удалось сохранить оценку темы: {error}")


def render_test_section(
    user_id,
    kind,
    module_id=None,
    label="Тестирование",
    audio_available=True
):
    """Отображает активную попытку, результат или кнопку старта."""

    # Streamlit может получить идентификатор темы из Pandas как numpy.int64.
    # Приводим идентификатор к обычному int для совместимости с базой данных.
    user_id = int(user_id)
    if module_id is not None:
        module_id = int(module_id)

    try:
        attempt = latest_attempt(
            user_id=user_id,
            module_id=module_id,
            kind=kind
        )
    except (ValueError, *DATABASE_ERRORS) as error:
        st.error(f"Не удалось загрузить попытку тестирования: {error}")
        return

    test_key = (
        f"{kind}_{module_id if module_id is not None else 'control'}"
    )

    # Незавершённая попытка восстанавливается из базы данных
    if attempt is not None and attempt["status"] == "active":
        st.info(
            "Найдена незавершённая попытка. "
            "Можно продолжить с сохранённого вопроса."
        )

        try:
            current_attempt = render_active_attempt(
                user_id,
                attempt["id"],
                loaded_attempt=attempt,
            )
        except (ValueError, *DATABASE_ERRORS) as error:
            st.error(f"Не удалось восстановить тест: {error}")
            return

        if current_attempt and current_attempt["status"] != "active":
            render_attempt_result(current_attempt)

        return

    # Если попытка завершена, сначала показываем её подробный результат.
    if attempt is not None:
        render_attempt_result(attempt)

        # Успешный тематический тест автоматически обновляет прогресс.
        # ON CONFLICT DO NOTHING не создаёт дубликатов истории.
        if (
            attempt["status"] == "passed"
            and kind in {"lesson", "listening"}
            and module_id is not None
            and module_id not in session_profile["completed"]
        ):
            complete_module(module_id, profile_id=user_id)
            session_profile["completed"].add(module_id)

        button_label = "Пройти тест повторно"
        button_key = f"retry_test_{test_key}"

    else:
        if kind in {"lesson", "control"}:
            st.caption(
                "20 заданий · 40 минут · порог прохождения — 90%."
            )
        else:
            question_count = len(
                listening_data[str(module_id)]["questions"]
            )
            st.caption(
                f"{question_count} заданий · 40 минут · "
                "порог прохождения — 90%."
            )

        button_label = "Начать тестирование"
        button_key = f"start_test_{test_key}"

    if st.button(
        button_label,
        key=button_key,
        type="primary",
        use_container_width=True,
        disabled=not audio_available
    ):
        try:
            prepared_questions = _build_test_questions(
                kind,
                module_id
            )

            start_attempt(
                user_id=user_id,
                module_id=module_id,
                questions=prepared_questions,
                kind=kind
            )

            st.rerun()

        except (ValueError, *DATABASE_ERRORS) as error:
            st.error(f"Не удалось начать тестирование: {error}")

    # Личную оценку можно поставить только после успешного прохождения темы.
    if kind in {"lesson", "listening"} and module_id is not None:
        if module_id in session_profile["completed"]:
            render_module_rating(module_id, user_id)


def render_test_page(user_id):
    """Показывает каталог тестов в виде адаптивных тематических карточек."""

    st.title("Тесты и задания")
    st.write(
        "Закрепляйте материал после уроков, выполняйте задания "
        "на аудирование и проверяйте знания по всему курсу."
    )

    # Если пользователь выбрал карточку, открываем полноценный тест.
    # Попытка уже создаётся обработчиком карточки, поэтому тест начинается
    # сразу после одного нажатия на кнопку.
    active_test = st.session_state.get("active_test_card")

    if active_test:
        if st.button(
            "← Вернуться ко всем тестам",
            key="close_active_test_card"
        ):
            st.session_state.pop("active_test_card", None)
            st.rerun()

        st.subheader(active_test["label"])

        audio_available = True
        if active_test["kind"] == "listening":
            audio_available = _render_listening_audio(
                active_test["module_id"]
            )

        render_test_section(
            user_id=user_id,
            kind=active_test["kind"],
            module_id=active_test["module_id"],
            label=active_test["label"],
            audio_available=audio_available,
        )
        return

    # Сообщение об ошибке запуска выводится уже в обычном потоке Streamlit.
    test_card_error = st.session_state.pop("test_card_error", None)
    if test_card_error:
        st.error(test_card_error)

    # Пакетная загрузка статусов тестирования.
    try:
        test_statuses = latest_attempt_statuses(int(user_id))
        default_status = "available"
    except (ValueError, *DATABASE_ERRORS):
        test_statuses = {}
        default_status = "error"
        st.warning("Не удалось загрузить статусы тестов.")
    # Формируем карточки по фактическому каталогу и банкам заданий.
    test_specs = []
    for module in catalog.itertuples(index=False):
        module_id = int(module.module_id)
        module_key = str(module_id)

        if module_key in questions_data:
            kind = "lesson"
            question_count = len(questions_data[module_key])
        elif module_key in listening_data:
            kind = "listening"
            question_count = len(
                listening_data[module_key].get("questions", [])
            )
        else:
            # Не показываем тему, если для неё пока нет банка заданий.
            continue

        category_label, visual_style, category_icon = (
            _test_category_meta(module.category)
        )
        audio_available = (
            _get_listening_audio_path(module_id) is not None
            if kind == "listening" else True
        )
        status = (
            test_statuses.get((kind, module_id), default_status)
            if audio_available else "audio_missing"
        )

        test_specs.append({
            "card_id": f"{kind}_{module_id}",
            "kind": kind,
            "module_id": module_id,
            "label": str(module.title),
            "title": (
                f"Тест к уроку «{module.title}»"
                if kind == "lesson"
                else f"Аудирование: «{module.title}»"
            ),
            "category": category_label,
            "style": visual_style,
            "icon": category_icon,
            "question_count": question_count,
            "status": status,
            "audio_available": audio_available,
            "description": "Тематические задания по материалу урока.",
        })

    # Общий контрольный тест не относится к отдельному модулю.
    control_status = test_statuses.get(("control", None), default_status)
    test_specs.append({
        "card_id": "control",
        "kind": "control",
        "module_id": None,
        "label": "Контрольный тест",
        "title": "Контрольный тест",
        "category": "Контрольный тест",
        "style": "control",
        "icon": "♛",
        "question_count": 20,
        "status": control_status,
        "audio_available": True,
        "description": "20 случайных вопросов по всему курсу.",
    })

    # Поиск и фильтрация тестов по данным учебного каталога.
    categories = ["Все категории"] + sorted({
        item["category"] for item in test_specs
    })
    status_options = [
        "Все статусы",
        "Доступен",
        "В процессе",
        "Пройден",
        "Можно повторить",
        "Время вышло",
        "Недоступен",
    ]

    filter_search, filter_category, filter_status = st.columns([1.55, 1, 1])
    with filter_search:
        search_query = st.text_input(
            "Поиск теста по теме или уроку",
            placeholder="Введите название темы...",
            key="test_cards_search",
        )
    with filter_category:
        selected_category = st.selectbox(
            "Категория",
            categories,
            key="test_cards_category",
        )
    with filter_status:
        selected_status = st.selectbox(
            "Статус",
            status_options,
            key="test_cards_status",
        )

    status_labels = {
        "available": "Доступен",
        "active": "В процессе",
        "passed": "Пройден",
        "failed": "Можно повторить",
        "timeout": "Время вышло",
        "audio_missing": "Недоступен",
        "error": "Недоступен",
    }

    filtered_specs = []
    for item in test_specs:
        if selected_category != "Все категории":
            if item["category"] != selected_category:
                continue

        if selected_status != "Все статусы":
            if status_labels.get(item["status"], "Недоступен") != selected_status:
                continue

        searchable_text = f"{item['title']} {item['category']}".casefold()
        if search_query.strip() and search_query.strip().casefold() not in searchable_text:
            continue

        filtered_specs.append(item)

    st.caption(
        f"Найдено тестов: {len(filtered_specs)} из {len(test_specs)}"
    )

    st.markdown(
        """
        <div class="test-page-tip">
            <span class="test-page-tip-icon">ⓘ</span>
            Порядок вопросов формируется случайным образом, чтобы вы лучше
            закрепляли материал. Результаты каждой попытки сохраняются отдельно.
            <span class="test-page-tip-spark">✦</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not filtered_specs:
        st.info("По выбранным параметрам тесты не найдены.")
        return

    # CSS определяет число колонок, а Python сохраняет порядок карточек.
    with st.container(key="test_grid"):
        for item in filtered_specs:
            with st.container(
                border=True,
                key=f"test_card_{item['style']}_{item['card_id']}",
            ):
                text_column, image_column = st.columns(
                    [1.8, 1],
                    vertical_alignment="center",
                )

                with text_column:
                    st.markdown(
                        f'<div class="test-card-category {item["style"]}">'
                        f'<span class="test-card-category-icon">{item["icon"]}</span>'
                        f'<strong>{escape(item["category"])}</strong>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<div class="test-card-title">{escape(item["title"])}</div>',
                        unsafe_allow_html=True,
                    )

                with image_column:
                    image_path = TEST_CARD_IMAGES.get(item["style"])
                    if image_path is not None and image_path.is_file():
                        st.image(str(image_path), width=138)
                    else:
                        st.markdown(
                            f'<div class="test-card-fallback-art">{item["icon"]}</div>',
                            unsafe_allow_html=True,
                        )

                st.markdown(
                    '<div class="test-card-meta">'
                    f'<span>ⓘ &nbsp;{item["question_count"]} вопросов</span>'
                    '<span>◷ &nbsp;40 мин</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )

                status = item["status"]
                status_text = status_labels.get(status, "Недоступен")
                st.markdown(
                    f'<div class="test-card-status {status}">'
                    f'{escape(status_text)}'
                    '</div>',
                    unsafe_allow_html=True,
                )

                if not item["audio_available"]:
                    button_label = "Аудио не найдено"
                elif status == "active":
                    button_label = "Продолжить тест  →"
                elif status in {"passed", "failed", "timeout"}:
                    button_label = "Пройти повторно  →"
                else:
                    button_label = "Начать тест  →"

                st.button(
                    button_label,
                    key=f"launch_test_{item['card_id']}",
                    type="primary",
                    use_container_width=True,
                    disabled=not item["audio_available"],
                    on_click=_launch_test_card,
                    args=(
                        int(user_id),
                        item["kind"],
                        item["module_id"],
                        item["label"],
                    ),
                )


# Функция отображения учебного материала.
def show_lesson(module_id, profile_id):
    """Показывает теорию или аудирование и запускает полный тест."""

    module_id = int(module_id)
    lesson = theory_data.get(str(module_id))

    # Темы 1–49: теория, словарик, примеры, диалоги и тест.
    if lesson is not None:
        st.header(lesson["title"])
        render_theory(lesson)

        st.divider()
        st.subheader("Проверка знаний")
        st.caption(
            "20 случайных по порядку заданий из этой темы. "
            "На выполнение отводится 40 минут."
        )

        render_test_section(
            user_id=profile_id,
            kind="lesson",
            module_id=module_id,
            label=lesson["title"]
        )

    # Темы 50–53: одна аудиозапись и все вопросы к ней.
    elif str(module_id) in listening_data:
        listening_module = listening_data[str(module_id)]

        st.header(listening_module["title"])
        st.caption(
            "Прослушайте одну аудиозапись целиком, затем ответьте "
            "на все вопросы True / False / Not Given."
        )

        audio_available = _render_listening_audio(module_id)

        render_test_section(
            user_id=profile_id,
            kind="listening",
            module_id=module_id,
            label=listening_module["title"],
            audio_available=audio_available
        )

    else:
        st.warning("Материалы для этой темы пока не найдены.")
        return

    # Прогресс обновляется автоматически после результата 90% и выше.
    st.divider()
    completed_modules = session_profile["completed"]

    if module_id in completed_modules:
        st.success("Тема пройдена и сохранена в учебном прогрессе.")
    else:
        st.info(
            "Тема будет автоматически отмечена пройденной после "
            "успешного завершения теста (не менее 90%)."
        )


# Переход к рекомендованному учебному модулю.
def open_recommended_lesson(module_id):

    # Запоминаем выбранный учебный модуль.
    st.session_state.active_lesson = int(module_id)

    # Переключаем страницу на каталог.
    st.session_state.navigation_page = "Уроки"
    st.session_state.mobile_navigation_page = "Уроки"

# Завершение пользовательского сеанса.
def logout():

    # Сначала отзываем токен в БД. Если запись не удалась, не сообщаем об успешном выходе.
    try:
        revoke_browser_session(st.session_state.get("browser_token"))
    except DATABASE_ERRORS:
        st.session_state.browser_logout_error = True
        return
    clear_login_state()
    st.query_params.clear()

# Единая пользовательская навигация для компьютера и телефона.
# Пользовательское меню включает пять основных разделов.
NAV_PAGES = [
    "Главная",
    "Уроки",
    "Тесты",
    "Мой прогресс",
    "Мой профиль",
]

NAV_LABELS = {
    "Главная": "⌂  Главная",
    "Уроки": "▣  Уроки",
    "Тесты": "✓  Тесты",
    "Мой прогресс": "▥  Мой прогресс",
    "Мой профиль": "○  Мой профиль",
}

# Сопоставление альтернативных названий разделов с пунктами меню.
PAGE_ALIASES = {
    "Каталог тем": "Уроки",
    "Тестирование": "Тесты",
    "Мои оценки": "Мой прогресс",
    "Моя траектория": "Мой прогресс",
    "История активности": "Мой прогресс",
    "Анализ модели": "Мой прогресс",
}


def sync_mobile_navigation():
    """Безопасная синхронизация мобильного меню."""

    st.session_state.navigation_page = st.session_state.get(
        "mobile_navigation_page", "Главная"
    )


def sync_desktop_navigation():
    """Безопасная синхронизация компьютерного меню."""

    st.session_state.mobile_navigation_page = st.session_state.get(
        "navigation_page", "Главная"
    )


def exit_technical_mode():
    """Вернуться из отдельного технического режима в пользовательский."""
    st.query_params.clear()


# Технический анализ доступен отдельным режимом по адресу ?mode=technical.
technical_mode = st.query_params.get("mode") == "technical"

# Инициализируем и при необходимости исправляем состояние навигации.
for state_key in ("navigation_page", "mobile_navigation_page"):
    current_page = st.session_state.get(state_key, "Главная")
    if current_page not in NAV_PAGES:
        current_page = PAGE_ALIASES.get(current_page, "Главная")
    st.session_state[state_key] = current_page

# Рассчитываем прогресс один раз и показываем его в боковой панели.
sidebar_completed = session_profile["completed"]
sidebar_completed_count = int(
    catalog["module_id"].isin(sidebar_completed).sum()
)
sidebar_total = len(catalog)
sidebar_percent = (
    sidebar_completed_count / sidebar_total * 100
    if sidebar_total else 0.0
)

# Боковая панель: аватар, имя, прогресс, навигация и выход из аккаунта.
with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-profile-card">
            <div class="sidebar-profile-top">
                <div class="sidebar-profile-avatar">{avatar_html}</div>
                <div class="sidebar-profile-copy">
                    <strong>{escape(auth_user["name"])}</strong>
                    <span>Личный профиль</span>
                </div>
            </div>
            <div class="sidebar-profile-progress">
                <div class="sidebar-profile-progress-label">
                    <span>Прогресс курса</span>
                    <strong>{sidebar_percent:.0f}%</strong>
                </div>
                <div class="sidebar-profile-progress-track">
                    <span style="width:{sidebar_percent:.2f}%"></span>
                </div>
                <small>{sidebar_completed_count} из {sidebar_total} уроков</small>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if technical_mode:
        st.markdown(
            '<div class="sidebar-nav-title">Технический режим</div>',
            unsafe_allow_html=True,
        )
        st.info("Раздел предназначен для проверки качества Funk SVD.")
        st.button(
            "← Вернуться в LangAce",
            key="exit_technical_mode",
            on_click=exit_technical_mode,
            use_container_width=True,
        )
        page = "Анализ модели"
    else:
        st.markdown(
            '<div class="sidebar-nav-title">Навигация</div>',
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Навигация",
            NAV_PAGES,
            format_func=lambda value: NAV_LABELS[value],
            key="navigation_page",
            on_change=sync_desktop_navigation,
            label_visibility="collapsed",
        )

    with st.container(key="sidebar_logout"):
        st.button(
            "Выйти из аккаунта",
            on_click=logout,
            use_container_width=True,
        )
        st.markdown(
            '<div class="sidebar-brand">✦ LangAce</div>',
            unsafe_allow_html=True,
        )

# Верхняя панель содержит только стилизованный логотип LangAce.
# Данные пользователя и прогресс курса находятся в боковой панели.
header_container = st.container(key="header_shell")
header_container.markdown(
    """
    <div class="lang-header">
        <div class="lang-header-brand">
            <div class="lang-brand">
                LangAce<span class="lang-brand-star">✦</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# На телефоне боковая панель заменяется компактной карточкой пользователя
# и выпадающей навигацией. На широком экране эти блоки скрыты CSS-правилами.
if not technical_mode:
    with st.container(key="mobile_profile_summary"):
        st.markdown(
            f"""
            <div class="mobile-profile-card">
                <div class="mobile-profile-avatar">{avatar_html}</div>
                <div class="mobile-profile-copy">
                    <strong>{escape(auth_user["name"])}</strong>
                    <span>Прогресс курса — {sidebar_percent:.0f}%</span>
                    <div class="mobile-profile-progress-track">
                        <span style="width:{sidebar_percent:.2f}%"></span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(key="mobile_nav", gap="medium"):
        st.selectbox(
            "Раздел приложения",
            options=NAV_PAGES,
            format_func=lambda value: NAV_LABELS[value],
            key="mobile_navigation_page",
            on_change=sync_mobile_navigation,
        )
        st.button("Выйти из аккаунта", key="mobile_logout_button",
                  on_click=logout, use_container_width=True)
else:
    with st.container(key="mobile_technical_nav", gap="medium"):
        st.caption("Технический режим")
        st.button("← Вернуться в LangAce", key="mobile_exit_technical",
                  on_click=exit_technical_mode, use_container_width=True)
        st.button("Выйти из аккаунта", key="mobile_technical_logout",
                  on_click=logout, use_container_width=True)

# Подготавливаем иллюстрацию главной страницы в соответствии с темой.
hero_asset_name = (
    "home_hero_illustration_dark.png"
    if current_theme == "dark"
    else "home_hero_illustration.png"
)
hero_asset_path = (
    Path(__file__).resolve().parent / "assets" / hero_asset_name
)
if hero_asset_path.exists():
    home_hero_image_src = (
        "data:image/png;base64,"
        + base64.b64encode(hero_asset_path.read_bytes()).decode("ascii")
    )
else:
    # Обработка отсутствующей иллюстрации.
    home_hero_image_src = ""


# Единые соответствия категорий из content/catalog.json.
# Один словарь используется главной страницей и каталогом,
# чтобы названия категорий не расходились между разделами.
CATEGORY_ICONS = {
    "Аудирование": "🎧",
    "Времена и глагольные конструкции": "📘",
    "Основы грамматики": "📖",
    "Модальные глаголы": "🧩",
    "Предлоги": "🧭",
    "Разговорный английский": "💬",
    "Тематическая лексика": "🗂️"
}
CATEGORY_STYLES = {
    "Аудирование": "listening",
    "Времена и глагольные конструкции": "grammar",
    "Основы грамматики": "grammar",
    "Модальные глаголы": "grammar",
    "Предлоги": "grammar",
    "Разговорный английский": "speaking",
    "Тематическая лексика": "vocabulary"
}


# Иллюстрации для карточек тестирования. Все файлы находятся в проекте,
# поэтому изображения работают и локально, и после публикации приложения.
TEST_CARD_ASSET_DIR = (
    Path(__file__).resolve().parent / "assets" / "test_cards"
)
TEST_CARD_IMAGES = {
    "grammar": TEST_CARD_ASSET_DIR / "grammar.png",
    "vocabulary": TEST_CARD_ASSET_DIR / "vocabulary.png",
    "speaking": TEST_CARD_ASSET_DIR / "speaking.png",
    "reading": TEST_CARD_ASSET_DIR / "reading.png",
    "listening": TEST_CARD_ASSET_DIR / "listening.png",
    "control": TEST_CARD_ASSET_DIR / "control.png",
}

# Те же тематические иллюстрации используются в каталоге уроков.
# Благодаря единой карте внешний вид разделов «Уроки» и «Тесты» согласован.
LESSON_CARD_IMAGES = {
    "grammar": TEST_CARD_ASSET_DIR / "grammar.png",
    "vocabulary": TEST_CARD_ASSET_DIR / "vocabulary.png",
    "speaking": TEST_CARD_ASSET_DIR / "speaking.png",
    "reading": TEST_CARD_ASSET_DIR / "reading.png",
    "listening": TEST_CARD_ASSET_DIR / "listening.png",
}


def _test_category_meta(category):
    """Возвращает подпись, стиль и небольшую метку для карточки теста."""

    value = str(category or "").casefold()

    if "аудирован" in value:
        return "Аудирование", "listening", "🎧"
    if "разговор" in value or "говорен" in value:
        return "Разговорная практика", "speaking", "💬"
    if "лекс" in value:
        return "Лексика", "vocabulary", "▤"
    if "чтен" in value:
        return "Чтение", "reading", "▣"
    if "письм" in value:
        return "Письмо", "reading", "✍️"
    if "произнош" in value:
        return "Произношение", "listening", "🎙️"

    # Времена, грамматические основы, предлоги и модальные глаголы.
    return "Грамматика", "grammar", "▱"


def _launch_test_card(user_id, kind, module_id, label):
    """Создаёт новую попытку или открывает уже активную попытку из карточки."""

    try:
        prepared_questions = _build_test_questions(kind, module_id)
        start_attempt(
            user_id=int(user_id),
            module_id=module_id,
            questions=prepared_questions,
            kind=kind,
        )
        st.session_state.active_test_card = {
            "kind": kind,
            "module_id": module_id,
            "label": label,
        }
        st.session_state.pop("test_card_error", None)
    except (ValueError, *DATABASE_ERRORS) as error:
        st.session_state.test_card_error = (
            f"Не удалось открыть тест: {error}"
        )



# Главная страница.
if page == "Главная":

    completed_modules = sidebar_completed
    completed_count = len(completed_modules)
    total_modules = len(catalog)
    course_progress = (
        completed_count / total_modules
        if total_modules else 0.0
    )

    test_summary = load_test_summary(profile_id, schema_ready=True)
    activity_records = load_activity(profile_id, limit=250, schema_ready=True)
    activity_dates = pd.to_datetime(
        pd.Series([item["occurred_at"] for item in activity_records]),
        errors="coerce"
    ).dt.date
    active_days = len({
        day for day in activity_dates
        if pd.notna(day)
    })

    average_test_score = (
        f'{test_summary["accuracy"]:.0f}%'
        if test_summary["total_questions"] else "—"
    )

    st.markdown(
        f"""
        <section class="home-hero">
            <div class="home-hero-copy">
                <h2>Добро пожаловать в LangAce</h2>
                <p>
                    Изучайте английский с удовольствием: проходите уроки,
                    тренируйте навыки и отслеживайте свой прогресс.
                </p>
            </div>
            <div class="home-hero-art" aria-hidden="true">
                <img src="{home_hero_image_src}"
                     alt=""
                     loading="eager">
            </div>
        </section>
        """,
        unsafe_allow_html=True
    )

    # Три главных показателя, как в утверждённом макете.
    # Общий прогресс уже отображается в верхней панели приложения.
    with st.container(key="home_stats_layout"):

        with st.container(key="home_stat_modules"):
            st.metric(
                "Пройдено уроков",
                f"{completed_count} из {total_modules}"
            )

        with st.container(key="home_stat_tests"):
            st.metric(
                "Средний результат тестов",
                average_test_score
            )

        with st.container(key="home_stat_days"):
            st.metric("Учебных дней", active_days)

    # Подготавливаем первые три непройденные темы.
    remaining_modules = catalog[
        ~catalog["module_id"].isin(completed_modules)
    ].head(3)

    # Основная колонка содержит уроки и категории.
    # Справа расположены план на сегодня и ближайшая цель.
    with st.container(key="home_dashboard_layout"):
        # Две независимые области: на ПК рядом, на узком экране друг под другом.
        with st.container(key="home_dashboard_main"):

            st.markdown(
                '<div class="section-heading">'
                '<h3>Продолжить обучение</h3>'
                '<span>Ваш следующий шаг</span></div>',
                unsafe_allow_html=True
            )

            if remaining_modules.empty:
                st.success(
                    "Поздравляем! Вы прошли все доступные учебные модули."
                )
            else:
                with st.container(key="home_continue_layout"):
                    for module in remaining_modules.itertuples(index=False):
                        style = CATEGORY_STYLES.get(module.category, "grammar")
                        icon = CATEGORY_ICONS.get(module.category, "📘")

                        with st.container(
                            border=True,
                            key=f"home_continue_{module.module_id}"
                        ):
                            st.markdown(
                                f'<div class="home-module-icon {style}">{icon}</div>',
                                unsafe_allow_html=True
                            )
                            st.caption(module.category)
                            st.markdown(
                                f'<div class="home-module-title">{escape(module.title)}</div>',
                                unsafe_allow_html=True
                            )
                            st.caption(f"Учебный модуль №{module.module_id}")
                            st.progress(0.0)
                            st.button(
                                "Продолжить →",
                                key=f"home_open_{module.module_id}",
                                type="primary",
                                use_container_width=True,
                                on_click=open_recommended_lesson,
                                args=(int(module.module_id),)
                            )

            # Популярные направления обучения.
            st.markdown(
                '<div class="section-heading">'
                '<h3>Популярные категории</h3>'
                '<span>Выберите навык для практики</span></div>',
                unsafe_allow_html=True
            )

            category_cards = [
                ("📘", "Грамматика", "grammar"),
                ("🗂️", "Лексика", "vocabulary"),
                ("💬", "Разговорная практика", "speaking"),
                ("📚", "Чтение", "reading"),
                ("🎧", "Аудирование", "listening"),
            ]
            with st.container(key="home_category_layout"):
                for icon, title, style in category_cards:
                    with st.container(
                        border=True,
                        key=f"home_category_{style}"
                    ):
                        st.markdown(
                            f'<div class="home-category-icon {style}">{icon}</div>'
                            f'<div class="home-category-title">{title}</div>',
                            unsafe_allow_html=True
                        )
                        st.button(
                            "Смотреть",
                            key=f"home_category_btn_{style}",
                            use_container_width=True,
                            on_click=lambda: st.session_state.update({
                                "navigation_page": "Уроки",
                                "mobile_navigation_page": "Уроки",
                            })
                        )

        with st.container(key="home_dashboard_side"):

            # План на сегодня.
            with st.container(
                border=True,
                key="home_today_plan"
            ):
                st.markdown("### 🎯 Сегодняшний план")
                st.caption("Три небольших шага для регулярной практики.")

                plan_items = [
                    ("✓", "Изучить следующий урок", "около 10–15 минут"),
                    ("○", "Закрепить материал тестом", "20 вопросов"),
                    ("✦", "Оценить пройденный урок", "1–10 баллов после урока"),
                ]

                for icon, title, duration in plan_items:
                    st.markdown(
                        f'<div class="home-plan-row">'
                        f'<span class="home-plan-icon">{icon}</span>'
                        f'<span class="home-plan-text"><b>{title}</b>'
                        f'<small>{duration}</small></span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

            # Ближайшая цель обучения.
            with st.container(
                border=True,
                key="home_next_goal"
            ):
                st.markdown("### ✨ Ближайшая цель")

                if remaining_modules.empty:
                    st.markdown(
                        '<div class="home-goal-title">'
                        'Все учебные модули завершены.'
                        '</div>',
                        unsafe_allow_html=True
                    )
                else:
                    next_module = remaining_modules.iloc[0]
                    st.markdown(
                        f'<div class="home-goal-title">'
                        f'Завершить модуль №{int(next_module["module_id"])}'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                    st.caption(escape(next_module["title"]))

                st.progress(course_progress)
                st.caption(
                    f"Пройдено {completed_count} из {total_modules} модулей"
                )

                st.button(
                    "Перейти к прогрессу →",
                    key="home_go_progress",
                    use_container_width=True,
                    on_click=lambda: st.session_state.update({
                        "navigation_page": "Мой прогресс",
                        "mobile_navigation_page": "Мой прогресс",
                    })
                )

    # Быстрый доступ к персональной учебной траектории.
    with st.container(
        border=True,
        key="home_recommendation_banner"
    ):
        st.markdown("### ✦ Персональная учебная траектория")

        rated_count = len(st.session_state.user_ratings)
        if rated_count >= 5:
            st.write(
                f"Вы оценили {rated_count} учебных тем. "
                "На основе ваших оценок мы подбираем следующие уроки с учётом ваших интересов."
            )
        else:
            st.write(
                "После успешного прохождения каждого урока поставьте ему "
                "оценку от 1 до 10. После пяти оценок откроется персональная траектория."
            )

        st.button(
            "Открыть мой прогресс и траекторию →",
            key="home_open_progress_trajectory",
            type="primary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({
                "navigation_page": "Мой прогресс",
                "mobile_navigation_page": "Мой прогресс",
            })
        )


# Страница каталога.
elif page == "Уроки":

    # Если выбран урок, открываем его вместо каталога.
    if st.session_state.get("active_lesson") is not None:

        if st.button("← Вернуться в каталог"):

            st.session_state.active_lesson = None
            st.rerun()

        show_lesson(
            st.session_state.active_lesson,
            profile_id
        )

        st.stop()

    st.title("Каталог учебных модулей")

    st.write(
        "Выберите интересующее направление "
        "изучения английского языка."
    )

    # Получаем список категорий из каталога.
    categories = ["Все категории"] + (
        catalog["category"].unique().tolist()
    )

    # Создаём две колонки для поиска и фильтрации.
    col1, col2 = st.columns([2, 1])

    with col1:
        search = st.text_input(
            "Поиск учебных модулей",
            placeholder="Введите название темы..."
        )

    with col2:
        selected_category = st.selectbox(
            "Категория",
            categories
        )

    # Создаём копию каталога для фильтрации.
    filtered_catalog = catalog.copy()

    # Фильтрация по выбранной категории.
    if selected_category != "Все категории":
        filtered_catalog = filtered_catalog[
            filtered_catalog["category"] == selected_category
        ]

    # Поиск по названию без учёта регистра.
    if search.strip():
        filtered_catalog = filtered_catalog[
            filtered_catalog["title"].str.contains(
                search.strip(),
                case=False,
                regex=False,
                na=False
            )
        ]

    # Отображаем количество найденных тем.
    st.caption(
        f"Найдено учебных модулей: "
        f"{len(filtered_catalog)} из {len(catalog)}"
    )

    st.divider()

    # Сообщение при отсутствии результатов.
    if filtered_catalog.empty:

        st.warning(
            "Учебные модули не найдены. "
            "Попробуйте изменить параметры поиска."
        )

    else:

        # Загружаем прогресс один раз, а не при каждой карточке.
        completed_modules = sidebar_completed

        # Сетка адаптируется к ширине экрана, не меняя порядок тем.
        with st.container(key="lesson_grid"):
            for module in filtered_catalog.itertuples(index=False):

                # Определяем оформление категории.
                icon = CATEGORY_ICONS.get(
                    module.category,
                    "📘"
                )

                style = CATEGORY_STYLES.get(
                    module.category,
                    "grammar"
                )

                with st.container(
                    border=True,
                    key=f"catalog_{style}_{module.module_id}"
                ):

                    # Заметная иконка и название категории.
                    st.markdown(
                        f"""
                        <div class="catalog-category">
                            <span class="catalog-category-icon">
                                {icon}
                            </span>
                            <span class="catalog-category-name">
                                {escape(module.category)}
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    # Название темы и тематическая иллюстрация располагаются
                    # рядом — так же, как в карточках раздела «Тесты».
                    lesson_text_column, lesson_image_column = st.columns(
                        [1.8, 1],
                        vertical_alignment="center"
                    )

                    with lesson_text_column:
                        st.subheader(module.title)
                        st.caption(
                            f"Учебный модуль №{module.module_id}"
                        )

                    with lesson_image_column:
                        image_path = LESSON_CARD_IMAGES.get(style)

                        if image_path is not None and image_path.is_file():
                            st.image(str(image_path), width=132)
                        else:
                            # Запасной вариант, если изображение категории
                            # отсутствует или файл был перемещён.
                            st.markdown(
                                f'<div class="catalog-card-fallback">{icon}</div>',
                                unsafe_allow_html=True
                            )

                    # Индикатор состояния учебного модуля.
                    if module.module_id in completed_modules:

                        st.markdown(
                            """
                            <div class="catalog-status catalog-status-done">
                                ✓ &nbsp; Пройден
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    else:

                        st.markdown(
                            """
                            <div class="catalog-status catalog-status-pending">
                                ○ &nbsp; Не пройден
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    # Кнопка открытия урока.
                    if st.button(
                        "Открыть урок",
                        key=f"open_lesson_{module.module_id}",
                        use_container_width=True
                    ):

                        st.session_state.active_lesson = (
                            module.module_id
                        )

                        st.rerun()



# Страница полноценного тестирования.
elif page == "Тесты":

    render_test_page(profile_id)


# Единая страница учебного прогресса и персональной траектории.
elif page == "Мой прогресс":

    st.title("Мой прогресс")
    st.caption(
        "Здесь объединены ваши достижения, история обучения "
        "и персональная последовательность следующих тем."
    )

    completed_modules = sidebar_completed
    user_ratings = st.session_state.user_ratings
    test_summary = load_test_summary(profile_id, schema_ready=True)
    activity_records = load_activity(profile_id=profile_id, limit=250, schema_ready=True)

    total_count = len(catalog)
    completed_count = int(
        catalog["module_id"].isin(completed_modules).sum()
    )
    remaining_count = total_count - completed_count
    course_progress = completed_count / total_count if total_count else 0.0

    average_topic_rating = (
        sum(user_ratings.values()) / len(user_ratings)
        if user_ratings else None
    )
    average_test_score = (
        f'{test_summary["accuracy"]:.0f}%'
        if test_summary["total_questions"] else "—"
    )

    activity_dates = pd.to_datetime(
        pd.Series([item["occurred_at"] for item in activity_records]),
        errors="coerce",
    ).dt.date
    active_days = len({day for day in activity_dates if pd.notna(day)})

    # Четыре независимых показателя: прохождение, тесты, предпочтения и активность.
    stat_columns = st.columns(4)
    stat_columns[0].metric(
        "Общий прогресс",
        f"{course_progress * 100:.0f}%",
        f"{completed_count} из {total_count} уроков",
    )
    stat_columns[1].metric(
        "Средний результат тестов",
        average_test_score,
        "процент правильных ответов",
    )
    stat_columns[2].metric(
        "Средняя оценка тем",
        f"{average_topic_rating:.1f}/10" if average_topic_rating is not None else "—",
        f"Оценено тем: {len(user_ratings)}",
    )
    stat_columns[3].metric(
        "Учебных дней",
        active_days,
        "дней с активностью",
    )

    st.progress(course_progress)
    st.divider()

    # Отображение персональной учебной траектории.
    st.subheader("✦ Персональная траектория")
    st.caption(
        "Рекомендации учитывают ваши оценки тем по шкале 1–10. "
        "Результаты тестов в процентах хранятся отдельно."
    )

    if len(user_ratings) < 5 or st.session_state.user_id is None:
        st.info(
            f"Для устойчивых персональных рекомендаций нужно не менее 5 оценённых тем. "
            f"Сейчас у вас {len(user_ratings)} из 5. "
            "Оценивайте каждый пройденный урок — оценки сохраняются автоматически в профиле."
        )
        st.progress(min(len(user_ratings) / 5, 1.0))
    else:
        try:
            with st.spinner("Обновляем вашу персональную траекторию..."):
                recommendations = get_recommendations(
                    model=st.session_state.model,
                    user_id=st.session_state.user_id,
                    user_ratings=user_ratings,
                    catalog=catalog,
                    top_n=TOP_N,
                    completed_ids=completed_modules,
                )

            if recommendations.empty:
                st.success("Вы изучили все темы, доступные для рекомендации.")
            else:
                recommendations = recommendations.merge(
                    catalog[["module_id", "category"]],
                    on="module_id",
                    how="left",
                )

                st.success(
                    f"Подобрано {len(recommendations)} следующих тем "
                    "на основе вашего профиля."
                )

                for row_start in range(0, len(recommendations), 2):
                    recommendation_columns = st.columns(2)
                    chunk = recommendations.iloc[row_start:row_start + 2]

                    for column, (position, (_, module)) in zip(
                        recommendation_columns,
                        enumerate(chunk.iterrows(), start=row_start + 1),
                    ):
                        with column:
                            with st.container(
                                border=True,
                                key=f"progress_recommendation_{int(module['module_id'])}",
                            ):
                                st.caption(
                                    f"Рекомендация №{position} · {module['category']} · "
                                    f"Учебный модуль №{int(module['module_id'])}"
                                )
                                st.subheader(str(module["title"]))
                                st.metric(
                                    "Предсказанная оценка",
                                    f"{float(module['predicted_rating']):.1f}/10",
                                )
                                st.progress(
                                    min(max(float(module["predicted_rating"]) / 10, 0.0), 1.0)
                                )
                                st.info(str(module["explanation"]))
                                st.button(
                                    "Перейти к уроку →",
                                    key=f"progress_open_recommendation_{int(module['module_id'])}",
                                    type="primary",
                                    use_container_width=True,
                                    on_click=open_recommended_lesson,
                                    args=(int(module["module_id"]),),
                                )

        except (ValueError, *DATABASE_ERRORS) as error:
            st.warning(f"Не удалось сформировать рекомендации: {error}")

    # Сохранённые оценки тем показываем здесь как часть персонального профиля.
    if user_ratings:
        with st.expander("Мои оценки тем (для персонализации)"):
            rating_rows = []
            module_titles = catalog.set_index("module_id")["title"].to_dict()
            for module_id, rating in sorted(user_ratings.items()):
                rating_rows.append({
                    "Учебный модуль": module_titles.get(module_id, f"Тема №{module_id}"),
                    "Оценка темы": f"{rating}/10",
                })
            st.dataframe(
                pd.DataFrame(rating_rows),
                hide_index=True,
                use_container_width=True,
            )

    st.divider()

    # Прогресс по категориям — отдельный блок той же страницы.
    st.subheader("Прогресс по направлениям")
    category_columns = st.columns(3)
    for index, category in enumerate(catalog["category"].drop_duplicates().tolist()):
        category_modules = catalog[catalog["category"] == category]
        category_total = len(category_modules)
        category_completed = int(
            category_modules["module_id"].isin(completed_modules).sum()
        )
        category_progress = category_completed / category_total if category_total else 0.0
        with category_columns[index % len(category_columns)]:
            with st.container(border=True, key=f"progress_category_{index}"):
                st.markdown(f"**{category}**")
                st.metric("Пройдено", f"{category_completed}/{category_total}")
                st.progress(category_progress)
                st.caption(f"{category_progress * 100:.0f}% курса категории")

    st.divider()

    # Отображение завершённых тем и истории активности.
    left_column, right_column = st.columns([1.05, 1.35])

    with left_column:
        st.subheader("Пройденные учебные модули")
        if not completed_modules:
            st.info("Вы пока не завершили ни одного урока.")
        else:
            completed_table = catalog[
                catalog["module_id"].isin(completed_modules)
            ][["module_id", "title", "category"]].copy()
            completed_table.columns = ["№", "Учебный модуль", "Категория"]
            st.dataframe(
                completed_table.sort_values("№"),
                hide_index=True,
                use_container_width=True,
            )

    with right_column:
        st.subheader("История активности")
        event_filters = {
            "Все события": None,
            "Пройденные уроки": "completed",
            "Снятые отметки": "uncompleted",
            "Правильные ответы": "quiz_correct",
            "Неправильные ответы": "quiz_incorrect",
            "Тесты пройдены": "test_passed",
            "Тесты не пройдены": "test_failed",
            "Время теста истекло": "test_timeout",
        }
        selected_filter = st.selectbox(
            "Тип активности",
            options=list(event_filters.keys()),
            key="progress_activity_filter",
        )
        # Для общего списка уже есть последние 250 событий из этой же БД.
        # Фильтр конкретного типа сохраняет полноценный поиск в истории.
        if event_filters[selected_filter] is None:
            activity = activity_records[:30]
        else:
            activity = load_activity(
                profile_id=profile_id,
                event_type=event_filters[selected_filter],
                limit=30,
                schema_ready=True,
            )
        if not activity:
            st.info("История пока пуста. Начните изучать уроки и проходить тесты.")
        else:
            activity_df = pd.DataFrame(activity)
            event_names = {
                "completed": "Урок пройден",
                "uncompleted": "Отметка снята",
                "quiz_correct": "Правильный ответ",
                "quiz_incorrect": "Неправильный ответ",
                "test_passed": "Тест пройден",
                "test_failed": "Тест не пройден",
                "test_timeout": "Время теста истекло",
            }
            activity_df["event_type"] = activity_df["event_type"].map(event_names).fillna(
                activity_df["event_type"]
            )
            activity_df["occurred_at"] = pd.to_datetime(
                activity_df["occurred_at"], errors="coerce"
            ).dt.strftime("%d.%m.%Y %H:%M")
            activity_df = activity_df.rename(columns={
                "occurred_at": "Дата и время",
                "event_type": "Событие",
                "title": "Учебный модуль",
                "category": "Категория",
            })
            display_columns = [
                column for column in ("Дата и время", "Событие", "Учебный модуль", "Категория")
                if column in activity_df.columns
            ]
            st.dataframe(
                activity_df[display_columns].head(15),
                hide_index=True,
                use_container_width=True,
            )

    if completed_count == total_count and total_count:
        st.success("Поздравляем! Все учебные модули пройдены.")
        st.balloons()


# ========================================
# ЛИЧНЫЙ КАБИНЕТ ПОЛЬЗОВАТЕЛЯ
# ========================================

elif page == "Мой профиль":

    st.title("Мой профиль")

    st.caption(
        "Управление аккаунтом и личная статистика"
    )

    # Получаем актуальные данные пользователя.
    profile_ratings = load_ratings(
        profile_id=profile_id
    )

    profile_progress = sidebar_completed

    total_modules = len(catalog)

    completed_count = len(profile_progress)

    progress_percent = (
        completed_count / total_modules * 100
        if total_modules > 0 else 0
    )

    # ====================================
    # ИНФОРМАЦИЯ ОБ АККАУНТЕ
    # ====================================

    with st.container(border=True):

        avatar_col, info_col = st.columns([1, 5])


        with avatar_col:

            st.markdown(
                f"""
                <div style="
                    width: 85px;
                    height: 85px;
                    background-color: #B8BBDD;
                    border-radius: 50%;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    overflow: hidden;
                ">
                    {avatar_html}
                </div>
                """,
                unsafe_allow_html=True
            )


        with info_col:

            st.subheader(auth_user["name"])

            st.markdown(
                f'<div class="lang-profile-email">'
                f'{escape(auth_user["email"])}'
                f'</div>',
                unsafe_allow_html=True
            )

            st.success(
                "Электронная почта подтверждена"
            )
 

    # ====================================
    # УПРАВЛЕНИЕ АВАТАРКОЙ
    # ====================================

    st.subheader("Фотография профиля")

    with st.container(border=True):

        message = st.session_state.pop(
            "profile_avatar_message", None
        )

        if message:

            st.success(message)

        with st.form(
            "avatar_form",
            clear_on_submit=True
        ):

            uploaded_avatar = st.file_uploader(
                "Выберите изображение",
                type=["png", "jpg", "jpeg", "webp"]
            )

            st.caption(
                "PNG, JPG, JPEG или WebP. "
                "Максимальный размер — 5 МБ."
            )

            submitted = st.form_submit_button(
                "Сохранить аватарку",
                type="primary",
                use_container_width=True
            )

        if submitted:

            if uploaded_avatar is None:

                st.warning(
                    "Сначала выберите изображение."
                )

            else:

                try:

                    saved = save_avatar(
                        user_id=profile_id,
                        session_version=auth_user[
                            "session_version"
                        ],
                        image_data=uploaded_avatar.getvalue()
                    )

                    if saved:

                        st.session_state.profile_avatar_message = (
                            "Аватарка успешно обновлена."
                        )

                        st.rerun()

                    else:

                        st.error(
                            "Не удалось сохранить аватарку."
                        )

                except ValueError as error:

                    st.error(str(error))

                except DATABASE_ERRORS:

                    st.error(
                        "Ошибка сохранения изображения."
                    )

        # Кнопка удаления доступна только
        # при наличии установленной аватарки.
        if avatar_data is not None:

            if st.button(
                "Удалить аватарку",
                use_container_width=True
            ):

                try:

                    removed = save_avatar(
                        user_id=profile_id,
                        session_version=auth_user[
                            "session_version"
                        ],
                        image_data=None
                    )

                    if removed:

                        st.session_state.profile_avatar_message = (
                            "Аватарка удалена."
                        )

                        st.rerun()

                    else:

                        st.error(
                            "Не удалось удалить аватарку."
                        )

                except DATABASE_ERRORS:

                    st.error(
                        "Ошибка базы данных."
                    )


    # ====================================
    # РЕДАКТИРОВАНИЕ ЛИЧНЫХ ДАННЫХ
    # ====================================

    st.subheader("Личные данные")

    with st.container(border=True):

        # Показываем сообщение после сохранения.
        if st.session_state.pop(
            "profile_name_saved", False
        ):

            st.success("Имя успешно изменено.")

        with st.form("edit_profile_form"):

            new_name = st.text_input(
                "Ваше имя",
                value=auth_user["name"],
                max_chars=50
            )

            st.caption(
                "Имя отображается в вашем профиле "
                "и в шапке приложения."
            )

            submitted = st.form_submit_button(
                "Сохранить изменения",
                type="primary",
                use_container_width=True
            )

        if submitted:

            if new_name.strip() == auth_user["name"]:

                st.info("Имя не было изменено.")

            else:

                try:

                    saved_name = change_name(
                        user_id=profile_id,
                        session_version=auth_user[
                            "session_version"
                        ],
                        new_name=new_name
                    )

                    if saved_name is not None:

                        # Обновляем данные текущего сеанса.
                        st.session_state.auth_user = {
                            **auth_user,
                            "name": saved_name
                        }

                        st.session_state.profile_name_saved = True

                        # Обновляем страницу и шапку.
                        st.rerun()

                    else:

                        st.error(
                            "Не удалось изменить имя. "
                            "Проверьте актуальность сеанса."
                        )

                except ValueError as error:

                    st.error(str(error))

                except DATABASE_ERRORS:

                    st.error(
                        "Не удалось сохранить изменения."
                    )
           

    # ====================================
    # ЛИЧНАЯ СТАТИСТИКА
    # ====================================

    st.subheader("Моя статистика")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Оценено тем",
            len(profile_ratings)
        )

    with col2:

        st.metric(
            "Пройдено уроков",
            f"{completed_count} из {total_modules}"
        )

    with col3:

        st.metric(
            "Общий прогресс",
            f"{progress_percent:.1f}%"
        )

    st.progress(
        progress_percent / 100
    )

    st.divider()


    # ====================================
    # НАСТРОЙКИ ВНЕШНЕГО ВИДА
    # ====================================

    st.subheader("Внешний вид")

    with st.container(border=True):

        if st.session_state.pop(
            "theme_saved", False
        ):

            st.success("Тема оформления изменена.")

        # Соответствие названий тем
        # значениям в базе данных.
        theme_options = {
            "Светлая": "light",
            "Тёмная": "dark"
        }

        with st.form("theme_settings_form"):

            selected_theme = st.radio(
                "Тема оформления",
                options=list(theme_options.keys()),
                index=(
                    0 if current_theme == "light"
                    else 1
                ),
                horizontal=True
            )

            st.caption(
                "Выбранная тема сохраняется "
                "в настройках вашего аккаунта."
            )

            submitted = st.form_submit_button(
                "Применить тему",
                type="primary",
                use_container_width=True
            )

        if submitted:

            new_theme = theme_options[selected_theme]

            if new_theme == current_theme:

                st.info("Эта тема уже используется.")

            else:

                try:

                    saved = save_theme(
                        user_id=profile_id,
                        session_version=auth_user[
                            "session_version"
                        ],
                        theme=new_theme
                    )

                    if saved:

                        st.session_state.theme_saved = True

                        st.rerun()

                    else:

                        st.error(
                            "Не удалось сохранить тему."
                        )

                except DATABASE_ERRORS:

                    st.error(
                        "Ошибка сохранения настроек."
                    )

    st.divider()



    # ====================================
    # БЕЗОПАСНОСТЬ АККАУНТА
    # ====================================

    st.subheader("Безопасность аккаунта")

    with st.container(border=True):

        st.markdown("#### Изменение пароля")

        st.caption(
            "После изменения пароля необходимо "
            "повторно войти в аккаунт."
        )

        with st.form(
            "change_password_form",
            clear_on_submit=True
        ):

            current_password = st.text_input(
                "Текущий пароль",
                type="password",
                max_chars=128
            )

            new_password = st.text_input(
                "Новый пароль",
                type="password",
                max_chars=128
            )

            confirm_password = st.text_input(
                "Повторите новый пароль",
                type="password",
                max_chars=128
            )

            st.caption(
                "Новый пароль должен содержать "
                "не менее 12 символов."
            )

            submitted = st.form_submit_button(
                "Изменить пароль",
                type="primary",
                use_container_width=True
            )

        if submitted:

            if not current_password:

                st.warning(
                    "Введите текущий пароль."
                )

            elif new_password != confirm_password:

                st.error(
                    "Новые пароли не совпадают."
                )

            else:

                try:

                    changed = change_password(
                        user_id=profile_id,
                        session_version=auth_user[
                            "session_version"
                        ],
                        current_password=current_password,
                        new_password=new_password
                    )

                    if changed:

                        # Смена session_version уже аннулировала все прежние токены.
                        clear_login_state((
                            "success", "Пароль успешно изменён. Войдите с новым паролем."
                        ))

                        st.rerun()

                    else:

                        st.error(
                            "Неверный текущий пароль "
                            "или операция временно "
                            "заблокирована."
                        )

                except ValueError as error:

                    st.error(str(error))

                except DATABASE_ERRORS:

                    st.error(
                        "Не удалось изменить пароль."
                    )

    st.divider()


    # ====================================
    # УПРАВЛЕНИЕ УЧЕБНЫМ ПРОГРЕССОМ
    # ====================================

    st.subheader("Управление учебным прогрессом")

    # Показываем сообщение после успешного сброса.
    if st.session_state.pop("progress_reset", False):

        st.success(
            "Учебный прогресс успешно сброшен."
        )

    with st.expander("Сбросить учебный прогресс"):

        st.warning(
            "Это действие удалит результаты тестов, "
            "историю активности и отметки "
            "о пройденных уроках."
        )

        st.caption(
            "Ваш аккаунт, личные данные "
            "и оценки предпочтений сохранятся."
        )

        with st.form(
            "reset_progress_form",
            clear_on_submit=True
        ):

            # Требуем явного подтверждения действия.
            confirmed = st.checkbox(
                "Я понимаю, что удалённые "
                "результаты нельзя восстановить."
            )

            submitted = st.form_submit_button(
                "Сбросить учебный прогресс",
                type="primary",
                use_container_width=True
            )

        if submitted:

            if not confirmed:

                st.warning(
                    "Подтвердите действие."
                )

            else:

                try:

                    reset_success = reset_learning_progress(
                        profile_id=profile_id,
                        session_version=auth_user[
                            "session_version"
                        ]
                    )

                    if reset_success:

                        # Сбрасываем выбранный урок.
                        st.session_state.pop(
                            "active_lesson", None
                        )

                        # Сохраняем сообщение об успехе.
                        st.session_state.progress_reset = True

                        # Обновляем статистику и шапку.
                        st.rerun()

                    else:

                        st.error(
                            "Не удалось сбросить прогресс. "
                            "Проверьте актуальность сеанса."
                        )

                except DATABASE_ERRORS:

                    st.error(
                        "Произошла ошибка базы данных."
                    )

    st.divider()


    # ====================================
    # УДАЛЕНИЕ АККАУНТА
    # ====================================

    st.subheader("Управление аккаунтом")

    with st.expander("Удалить аккаунт"):

        st.error(
            "Удаление аккаунта приведёт к потере "
            "всех личных данных, оценок, результатов "
            "тестов и учебного прогресса."
        )

        st.caption(
            "Это действие нельзя отменить."
        )

        with st.form(
            "delete_account_form",
            clear_on_submit=True
        ):

            delete_password = st.text_input(
                "Введите текущий пароль",
                type="password",
                max_chars=128
            )

            delete_confirmation = st.text_input(
                'Для подтверждения введите слово "УДАЛИТЬ"'
            )

            submitted = st.form_submit_button(
                "Удалить аккаунт навсегда",
                type="primary",
                use_container_width=True
            )

        if submitted:

            # Проверяем подтверждение пользователя.
            if delete_confirmation.strip() != "УДАЛИТЬ":

                st.warning(
                    'Введите слово "УДАЛИТЬ".'
                )

            elif not delete_password:

                st.warning(
                    "Введите текущий пароль."
                )

            else:

                try:

                    deleted = delete_account(
                        user_id=profile_id,
                        session_version=auth_user[
                            "session_version"
                        ],
                        password=delete_password
                    )

                    if deleted:

                        # Внешний ключ удаляет токены вместе с аккаунтом.
                        clear_login_state(("success", "Ваш аккаунт успешно удалён."))

                        # Возвращаемся на страницу входа.
                        st.rerun()

                    else:

                        st.error(
                            "Неверный пароль, "
                            "недействительный сеанс "
                            "или временная блокировка."
                        )

                except DATABASE_ERRORS:

                    st.error(
                        "Не удалось удалить аккаунт."
                    )

    st.divider()


    # Кнопка завершения сеанса.
    st.button(
        "Выйти из аккаунта",
        key="profile_logout",
        on_click=logout,
        use_container_width=True
    )


# Страница оценки качества.
elif page == "Анализ модели":

    st.title("Анализ качества рекомендательной модели")

    st.write(
        "Экспериментальная оценка точности "
        "предсказаний алгоритма Funk SVD."
    )

    st.caption(
        "Исследование проводится на исходной "
        "синтетической матрице оценок."
    )

    st.divider()

    # ========================================
    # ПАРАМЕТРЫ МАТЕМАТИЧЕСКОЙ МОДЕЛИ
    # ========================================

    st.subheader("Параметры модели")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Скрытые факторы (k)",
        MODEL_SETTINGS["k"]
    )

    col2.metric(
        "Скорость обучения",
        MODEL_SETTINGS["lr"]
    )

    col3.metric(
        "Регуляризация",
        MODEL_SETTINGS["reg"]
    )

    col4.metric(
        "Количество эпох",
        MODEL_SETTINGS["n_epochs"]
    )

    with st.expander("Описание параметров"):

        st.markdown("""
        - **k** — количество скрытых факторов.
        - **γ (lr)** — скорость градиентного спуска.
        - **λ (reg)** — коэффициент регуляризации.
        - **Количество эпох** — число проходов
          по обучающим данным.
        """)

        st.latex(
            r"\hat{r}_{ui}=\mu+b_u+b_i+p_u^Tq_i"
        )

    st.divider()

    # ========================================
    # ЗАПУСК ЭКСПЕРИМЕНТА
    # ========================================

    st.subheader("Экспериментальная проверка")

    st.write(
        "Известные оценки разделяются на обучающую "
        "и тестовую выборки в соотношении 80/20. "
        "Все три модели проверяются на одинаковых "
        "тестовых данных."
    )

    if st.button(
        "Запустить оценку качества модели",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            "Выполняется обучение и сравнение моделей..."
        ):

            # Используем исходную матрицу без оценок
            # текущего пользователя.
            result = evaluate_model(
                base_matrix,
                **MODEL_SETTINGS
            )

            # Сохраняем результат в текущем сеансе.
            st.session_state.metrics_result = result

    # Проверяем, проводился ли эксперимент.
    if "metrics_result" not in st.session_state:

        st.info(
            "Нажмите кнопку для запуска эксперимента."
        )

    else:

        result = st.session_state.metrics_result

        st.success(
            "Экспериментальная проверка завершена."
        )

        # ========================================
        # ХАРАКТЕРИСТИКИ ВЫБОРОК
        # ========================================

        st.subheader("Характеристики выборок")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Всего известных оценок",
            result["n_known"]
        )

        col2.metric(
            "Обучающая выборка",
            result["n_train"]
        )

        col3.metric(
            "Тестовая выборка",
            result["n_test"]
        )

        # Данные для круговой диаграммы.
        split_data = pd.DataFrame({
            "Выборка": [
                "Обучающая",
                "Тестовая"
            ],
            "Количество оценок": [
                result["n_train"],
                result["n_test"]
            ]
        })

        fig_split = px.pie(
            split_data,
            names="Выборка",
            values="Количество оценок",
            hole=0.5,
            color_discrete_sequence=[
                "#71383E",
                "#B8BBDD"
            ]
        )

        fig_split.update_traces(
            textinfo="percent+label"
        )

        fig_split.update_layout(
            height=350
        )

        show_theme_chart(
            fig_split,
            use_container_width=True
        )

        st.divider()

        # ========================================
        # СРАВНЕНИЕ АЛГОРИТМОВ
        # ========================================

        st.subheader("Сравнение моделей")

        # Формируем таблицу фактических результатов.
        comparison = [
            {
                "Модель": "Funk SVD",
                "RMSE": result["funk_svd"]["rmse"],
                "MAE": result["funk_svd"]["mae"]
            },
            {
                "Модель": "Базовая модель (среднее)",
                "RMSE": result["baseline"]["rmse"],
                "MAE": result["baseline"]["mae"]
            }
        ]

        # Добавляем Surprise, если библиотека доступна.
        if result["surprise"] is not None:

            comparison.append({
                "Модель": "Surprise SVD",
                "RMSE": result["surprise"]["rmse"],
                "MAE": result["surprise"]["mae"]
            })

        else:

            st.warning(
                result["surprise_error"]
                or "Surprise недоступна."
            )

        comparison_df = pd.DataFrame(comparison)

        st.dataframe(
            comparison_df,
            hide_index=True,
            use_container_width=True,
            column_config={
                "RMSE": st.column_config.NumberColumn(
                    "RMSE",
                    format="%.4f"
                ),
                "MAE": st.column_config.NumberColumn(
                    "MAE",
                    format="%.4f"
                )
            }
        )

        st.caption(
            "Чем меньше RMSE и MAE, "
            "тем точнее предсказания модели."
        )

        # Преобразуем таблицу для построения
        # групповой столбчатой диаграммы.
        chart_data = comparison_df.melt(
            id_vars="Модель",
            value_vars=["RMSE", "MAE"],
            var_name="Метрика",
            value_name="Ошибка"
        )

        fig_comparison = px.bar(
            chart_data,
            x="Модель",
            y="Ошибка",
            color="Метрика",
            barmode="group",
            text_auto=".4f",
            color_discrete_map={
                "RMSE": "#71383E",
                "MAE": "#263B64"
            }
        )

        fig_comparison.update_layout(
            height=450,
            xaxis_title="Алгоритм",
            yaxis_title="Значение ошибки"
        )

        show_theme_chart(
            fig_comparison,
            use_container_width=True
        )

        st.divider()

        # ========================================
        # ПРОВЕРКА ТРЕБОВАНИЙ КУРСОВОЙ
        # ========================================

        st.subheader("Проверка критериев качества")

        if result["rmse_target_met"]:

            st.success(
                "Требование 1 выполнено: "
                "RMSE модели не превышает 1,5."
            )

        else:

            st.error(
                "Требование 1 не выполнено: "
                "RMSE превышает 1,5."
            )

        if result["better_than_baseline"]:

            st.success(
                "Требование 2 выполнено: "
                "Funk SVD точнее базовой модели "
                "по метрике RMSE."
            )

        else:

            st.error(
                "Требование 2 не выполнено: "
                "Funk SVD не превосходит базовую модель."
            )

        # Вычисляем относительное снижение RMSE.
        own_rmse = result["funk_svd"]["rmse"]
        baseline_rmse = result["baseline"]["rmse"]

        if baseline_rmse > 0:

            improvement = (
                (baseline_rmse - own_rmse)
                / baseline_rmse * 100
            )

            st.metric(
                "Относительное снижение RMSE",
                f"{improvement:.2f}%"
            )

        st.divider()

        # ========================================
        # МАТЕМАТИЧЕСКИЕ ФОРМУЛЫ МЕТРИК
        # ========================================

        st.subheader("Используемые метрики")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("**RMSE**")

            st.latex(
                r"RMSE=\sqrt{\frac{1}{N}"
                r"\sum_{i=1}^{N}(r_i-\hat{r}_i)^2}"
            )

            st.write(
                "Среднеквадратичная ошибка "
                "предсказанных оценок."
            )

        with col2:

            st.markdown("**MAE**")

            st.latex(
                r"MAE=\frac{1}{N}"
                r"\sum_{i=1}^{N}|r_i-\hat{r}_i|"
            )

            st.write(
                "Средняя абсолютная ошибка "
                "предсказанных оценок."
            )

        st.caption(
            "Полученные результаты характеризуют "
            "качество модели на синтетических данных "
            "и не являются доказательством её "
            "эффективности на реальных учащихся."
        )

