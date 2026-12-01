
"""Модуль отправки электронных писем LangAce."""

import ssl
import smtplib

from email.message import EmailMessage
from config import get_setting


def send_code_email(email, code, purpose):
    """Отправка письма с временным кодом."""

    # Получаем параметры почтового сервера.
    smtp_host = get_setting("SMTP_HOST")
    smtp_user = get_setting("SMTP_USER")
    smtp_password = get_setting("SMTP_PASSWORD")

    smtp_security = str(get_setting("SMTP_SECURITY", "ssl")).lower()

    smtp_sender = get_setting("SMTP_FROM") or smtp_user

    # Проверяем наличие обязательных настроек.
    if not all([
        smtp_host,
        smtp_user,
        smtp_password
    ]):

        raise RuntimeError(
            "Настройки почтового сервера не заполнены."
        )

    # Поддерживаем только защищённые подключения.
    if smtp_security not in ("ssl", "starttls"):

        raise RuntimeError(
            "Некорректный режим защиты SMTP."
        )

    default_port = (
        "465" if smtp_security == "ssl" else "587"
    )

    smtp_port = int(
        get_setting("SMTP_PORT", default_port)
    )

    # Определяем назначение письма.
    if purpose == "email_verification":

        subject = "LangAce — подтверждение почты"

        action = "подтверждения электронной почты"

    elif purpose == "password_reset":

        subject = "LangAce — восстановление пароля"

        action = "восстановления пароля"

    else:

        raise ValueError(
            "Неизвестное назначение письма."
        )

    # Создаём электронное письмо.
    message = EmailMessage()

    message["Subject"] = subject
    message["From"] = smtp_sender
    message["To"] = email

    # Текстовая версия письма.
    message.set_content(
        f"Здравствуйте!\n\n"
        f"Ваш код для {action}: {code}\n\n"
        f"Код действителен в течение 10 минут.\n"
        f"Никому не сообщайте этот код.\n\n"
        f"Если вы не запрашивали код, "
        f"проигнорируйте это письмо.\n\n"
        f"Команда LangAce"
    )

    # HTML-версия письма.
    message.add_alternative(
        f"""
        <html>
        <body style="
            background-color: #FAF9FC;
            font-family: Arial, sans-serif;
            color: #19142D;
            padding: 24px;
        ">

            <div style="
                max-width: 520px;
                margin: auto;
                background-color: #FFFFFF;
                border: 1px solid #B8BBDD;
                border-radius: 16px;
                overflow: hidden;
            ">

                <div style="
                    background-color: #263B64;
                    padding: 25px;
                    text-align: center;
                    color: #FFFFFF;
                ">

                    <h1 style="margin: 0;">
                        LangAce
                    </h1>

                    <p style="color: #D3DDED;">
                        Твой путь к английскому
                    </p>

                </div>

                <div style="
                    padding: 30px;
                    text-align: center;
                ">

                    <h2>Ваш код подтверждения</h2>

                    <p>
                        Используйте этот код для {action}.
                    </p>

                    <div style="
                        background-color: #E8E7F2;
                        color: #263B64;
                        border-radius: 12px;
                        padding: 20px;
                        margin: 25px 0;
                        font-size: 36px;
                        font-weight: bold;
                        letter-spacing: 10px;
                    ">

                        {code}

                    </div>

                    <p style="color: #71383E;">
                        Код действителен 10 минут.
                    </p>

                    <p>
                        Никому не сообщайте этот код.
                    </p>

                    <p style="
                        color: #625C75;
                        font-size: 13px;
                    ">

                        Если вы не запрашивали код,
                        проигнорируйте это письмо.

                    </p>

                </div>

                <div style="
                    background-color: #E8E7F2;
                    padding: 15px;
                    text-align: center;
                    font-size: 12px;
                ">

                    LangAce — персональное
                    изучение английского языка

                </div>

            </div>

        </body>
        </html>
        """,
        subtype="html"
    )

    # Создаём защищённый TLS-контекст.
    context = ssl.create_default_context()

    try:

        # Подключение через SMTP SSL.
        if smtp_security == "ssl":

            with smtplib.SMTP_SSL(
                smtp_host,
                smtp_port,
                context=context,
                timeout=15
            ) as server:

                server.login(
                    smtp_user,
                    smtp_password
                )

                server.send_message(message)

        # Подключение через STARTTLS.
        else:

            with smtplib.SMTP(
                smtp_host,
                smtp_port,
                timeout=15
            ) as server:

                server.ehlo()

                server.starttls(context=context)

                server.ehlo()

                server.login(
                    smtp_user,
                    smtp_password
                )

                server.send_message(message)

    except (smtplib.SMTPException, OSError):

        # Не показываем пользователю внутренние
        # сведения о почтовом сервере.
        raise RuntimeError(
            "Не удалось отправить письмо. "
            "Попробуйте позднее."
        ) from None
