
"""Графический интерфейс авторизации LangAce."""

import base64
from pathlib import Path

import streamlit as st

from database import DATABASE_ERRORS

from auth import (
    register_account,
    authenticate_account,
    request_verification_email,
    verify_email_code,
    request_password_reset,
    reset_password
)


# ========================================
# ПЕРЕКЛЮЧЕНИЕ ЭКРАНОВ АВТОРИЗАЦИИ
# ========================================

def go_to(screen, message=None):
    """Переход к другому экрану авторизации."""

    st.session_state.auth_screen = screen

    # Сохраняем сообщение до следующего обновления.
    if message is not None:
        st.session_state.auth_message = message

    st.rerun()


def back_to_login():
    """Возвращение на страницу входа."""

    st.session_state.pop("auth_pending", None)
    st.session_state.pop("auth_reset_email", None)

    go_to("login")


# ========================================
# СТРАНИЦА ВХОДА
# ========================================

def show_login():

    st.header("Добро пожаловать!")

    st.caption(
        "Войдите, чтобы продолжить обучение."
    )

    with st.form(
        "login_form",
        clear_on_submit=True
    ):

        email = st.text_input(
            "Электронная почта",
            max_chars=254,
            placeholder="example@mail.com"
        )

        password = st.text_input(
            "Пароль",
            type="password",
            max_chars=128
        )

        submitted = st.form_submit_button(
            "Войти в аккаунт",
            type="primary",
            use_container_width=True
        )

    if submitted:

        try:

            account = authenticate_account(
                email,
                password
            )

            if account is None:

                st.error(
                    "Неверная почта или пароль. "
                    "Возможно, вход временно заблокирован."
                )

            elif account["status"] == "verification_required":

                # Аккаунт существует, но почта
                # ещё не подтверждена.
                st.session_state.auth_pending = {
                    "user_id": account["user_id"],
                    "email": account["email"]
                }

                go_to("verification")

            else:

                # Сохраняем сведения об успешно
                # авторизованном пользователе.
                st.session_state.auth_user = account

                st.session_state.pop(
                    "auth_pending", None
                )

                st.session_state.pop(
                    "auth_reset_email", None
                )

                st.rerun()

        except DATABASE_ERRORS:

            st.error(
                "Ошибка базы данных. "
                "Попробуйте позднее."
            )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "Регистрация",
            use_container_width=True
        ):

            go_to("register")

    with col2:

        if st.button(
            "Забыли пароль?",
            use_container_width=True
        ):

            go_to("reset_request")


# ========================================
# СТРАНИЦА РЕГИСТРАЦИИ
# ========================================

def show_registration():

    st.header("Создание аккаунта")

    st.caption(
        "Начните свой персональный путь "
        "изучения английского языка."
    )

    with st.form(
        "registration_form",
        clear_on_submit=True
    ):

        name = st.text_input(
            "Ваше имя",
            max_chars=50
        )

        email = st.text_input(
            "Электронная почта",
            max_chars=254
        )

        password = st.text_input(
            "Пароль",
            type="password",
            max_chars=128
        )

        confirm_password = st.text_input(
            "Повторите пароль",
            type="password",
            max_chars=128
        )

        st.caption(
            "Пароль должен содержать "
            "не менее 12 символов."
        )

        submitted = st.form_submit_button(
            "Создать аккаунт",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if password != confirm_password:

            st.error("Пароли не совпадают.")

        else:

            try:

                # Создаём новый аккаунт.
                user_id = register_account(
                    name,
                    email,
                    password
                )

            except ValueError as error:

                st.error(str(error))

            except DATABASE_ERRORS:

                st.error(
                    "Не удалось создать аккаунт."
                )

            else:

                # Запоминаем неподтверждённый аккаунт.
                st.session_state.auth_pending = {
                    "user_id": user_id,
                    "email": email.strip()
                }

                try:

                    with st.spinner(
                        "Отправляем письмо..."
                    ):

                        request_verification_email(
                            user_id
                        )

                    message = (
                        "success",
                        "Код отправлен на вашу почту."
                    )

                except (
                    ValueError,
                    RuntimeError,
                    *DATABASE_ERRORS
                ):

                    message = (
                        "warning",
                        "Аккаунт создан, но отправить "
                        "письмо не удалось. "
                        "Попробуйте отправить код повторно "
                        "через минуту."
                    )

                go_to(
                    "verification",
                    message
                )

    if st.button("← Вернуться ко входу"):

        back_to_login()


# ========================================
# ПОДТВЕРЖДЕНИЕ ЭЛЕКТРОННОЙ ПОЧТЫ
# ========================================

def show_verification():

    pending = st.session_state.get(
        "auth_pending"
    )

    if pending is None:

        back_to_login()
        return

    st.header("Подтверждение почты")

    st.write(
        "Введите шестизначный код, "
        "отправленный на адрес:"
    )

    st.text(pending["email"])

    with st.form(
        "verification_form",
        clear_on_submit=True
    ):

        code = st.text_input(
            "Код подтверждения",
            max_chars=6,
            placeholder="000000"
        )

        submitted = st.form_submit_button(
            "Подтвердить почту",
            type="primary",
            use_container_width=True
        )

    if submitted:

        try:

            verified = verify_email_code(
                pending["user_id"],
                code
            )

            if verified:

                st.session_state.pop(
                    "auth_pending", None
                )

                # После подтверждения пользователь
                # должен войти со своим паролем.
                go_to(
                    "login",
                    (
                        "success",
                        "Почта подтверждена! "
                        "Теперь войдите в аккаунт."
                    )
                )

            else:

                st.error(
                    "Код неверный, просрочен "
                    "или исчерпаны попытки ввода."
                )

        except (RuntimeError, *DATABASE_ERRORS):

            st.error(
                "Не удалось проверить код."
            )

    st.caption(
        "Код действителен 10 минут. "
        "Допускается до 5 попыток ввода."
    )

    if st.button(
        "Отправить код повторно",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Отправляем письмо..."
            ):

                request_verification_email(
                    pending["user_id"]
                )

            st.success("Новый код отправлен.")

        except ValueError as error:

            st.warning(str(error))

        except (RuntimeError, *DATABASE_ERRORS):

            st.error(
                "Не удалось отправить письмо."
            )

    if st.button("← Вернуться ко входу"):

        back_to_login()


# ========================================
# ЗАПРОС ВОССТАНОВЛЕНИЯ ПАРОЛЯ
# ========================================

def show_reset_request():

    st.header("Восстановление пароля")

    st.write(
        "Введите электронную почту "
        "своего аккаунта."
    )

    with st.form(
        "reset_request_form",
        clear_on_submit=True
    ):

        email = st.text_input(
            "Электронная почта",
            max_chars=254
        )

        submitted = st.form_submit_button(
            "Получить код",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if not email.strip():

            st.warning(
                "Введите электронную почту."
            )

        else:

            try:

                with st.spinner(
                    "Обрабатываем запрос..."
                ):

                    request_password_reset(email)

            except (RuntimeError, *DATABASE_ERRORS):

                # Не раскрываем информацию
                # о существовании аккаунта.
                pass

            st.session_state.auth_reset_email = (
                email.strip()
            )

            go_to(
                "reset_confirm",
                (
                    "info",
                    "Если адрес связан с подтверждённым "
                    "аккаунтом, на него будет отправлен код."
                )
            )

    if st.button("← Вернуться ко входу"):

        back_to_login()


# ========================================
# УСТАНОВКА НОВОГО ПАРОЛЯ
# ========================================

def show_reset_confirm():

    email = st.session_state.get(
        "auth_reset_email"
    )

    if not email:

        go_to("reset_request")
        return

    st.header("Создание нового пароля")

    st.text(email)

    with st.form(
        "reset_confirm_form",
        clear_on_submit=True
    ):

        code = st.text_input(
            "Код из письма",
            max_chars=6
        )

        password = st.text_input(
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
            "Не менее 12 символов."
        )

        submitted = st.form_submit_button(
            "Сохранить новый пароль",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if password != confirm_password:

            st.error("Пароли не совпадают.")

        else:

            try:

                changed = reset_password(
                    email,
                    code,
                    password
                )

                if changed:

                    st.session_state.pop(
                        "auth_reset_email", None
                    )

                    go_to(
                        "login",
                        (
                            "success",
                            "Пароль успешно изменён. "
                            "Войдите с новым паролем."
                        )
                    )

                else:

                    st.error(
                        "Код неверный, просрочен "
                        "или исчерпаны попытки ввода."
                    )

            except ValueError as error:

                st.error(str(error))

            except (RuntimeError, *DATABASE_ERRORS):

                st.error(
                    "Не удалось изменить пароль."
                )

    if st.button("Запросить новый код"):

        go_to("reset_request")

    if st.button("← Вернуться ко входу"):

        back_to_login()


# ========================================
# ГЛАВНАЯ ФУНКЦИЯ ИНТЕРФЕЙСА
# ========================================

def show_auth():
    """Отображение адаптивной страницы авторизации LangAce."""

    st.markdown(
        """
        <div class="auth-brand">
            <span>LangAce</span><i>✦</i>
        </div>
        <div class="auth-brand-caption">
            Персональное изучение английского языка
        </div>
        """,
        unsafe_allow_html=True
    )

    form_column, illustration_column = st.columns([1.08, 0.92])

    with form_column:
        with st.container(border=True, key="auth_form_card"):
            screen = st.session_state.get("auth_screen", "login")

            message = st.session_state.pop("auth_message", None)
            if message is not None:
                message_type, message_text = message
                if message_type == "success":
                    st.success(message_text)
                elif message_type == "warning":
                    st.warning(message_text)
                else:
                    st.info(message_text)

            if screen == "register":
                show_registration()
            elif screen == "verification":
                show_verification()
            elif screen == "reset_request":
                show_reset_request()
            elif screen == "reset_confirm":
                show_reset_confirm()
            else:
                show_login()

            st.caption(
                "LangAce — ваш персональный помощник "
                "в изучении английского языка."
            )

    with illustration_column:
        with st.container(key="auth_illustration"):
            # Загрузка иллюстрации страницы авторизации
            # из локальных ресурсов приложения.
            illustration_path = (
                Path(__file__).resolve().parent
                / "assets"
                / "auth_illustration.png"
            )

            if illustration_path.exists():
                illustration_data = base64.b64encode(
                    illustration_path.read_bytes()
                ).decode("ascii")

                st.markdown(
                    f"""
                    <div class="auth-art-card auth-art-image">
                        <img
                            src="data:image/png;base64,{illustration_data}"
                            alt="Иллюстрация учебного пространства LangAce">
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                # Альтернативное оформление при отсутствии изображения.
                st.markdown(
                    """
                    <div class="auth-art-card">
                        <div class="auth-art-orbit"></div>
                        <div class="auth-art-plant">🪴</div>
                        <div class="auth-art-laptop">💻</div>
                        <div class="auth-art-books">📚</div>
                        <div class="auth-art-mug">☕</div>
                        <div class="auth-art-checklist">
                            <b>Мой план</b>
                            <span>✓ Уроки</span>
                            <span>✓ Практика</span>
                            <span>✓ Тесты</span>
                            <span>✓ Цели</span>
                        </div>
                        <div class="auth-art-caption">
                            Учитесь в своём темпе — шаг за шагом
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
