"""Синхронизация cookie через встроенный компонент Streamlit v2.

В Community Cloud нет собственного HTTP-обработчика Set-Cookie, поэтому
cookie доступна JavaScript (не HttpOnly). Токен не передаётся через URL.
"""
import secrets
import streamlit as st
from browser_session_store import SESSION_TTL

COOKIE_NAME = "langace_session_v1"

# Код компонента постоянный: данные передаются отдельно, не вставляются в JS.
COOKIE_JS = r'''
export default function({parentElement, data, setStateValue}) {
    const marker = parentElement.querySelector("#langace-cookie-marker");
    if (!data || marker.dataset.operation === data.id) return;
    marker.dataset.operation = data.id;
    let ok = false;
    let token = null;
    const name = "langace_session_v1";
    const read = () => {
        const part = document.cookie.split(/;\s*/).find(x => x.startsWith(name + "="));
        return part ? part.slice(name.length + 1) : null;
    };
    try {
        const secure = location.protocol === "https:";
        const local = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
        const flags = "; Path=/; SameSite=Lax" + (secure ? "; Secure" : "");
        if (data.action === "read") {
            token = read();
            ok = true;
        } else if (data.action === "set" && (secure || local)) {
            const age = Math.max(0, Math.min(data.ttl, data.expires - Math.floor(Date.now()/1000)));
            if (/^[A-Za-z0-9_-]{43}$/.test(data.token) && age > 0) {
                document.cookie = name + "=" + data.token + "; Max-Age=" + age + flags;
                ok = read() === data.token;
            }
        } else if (data.action === "clear") {
            // Серверный токен уже отозван до удаления cookie.
            document.cookie = name + "=; Max-Age=0" + flags;
            ok = read() === null;
        }
    } catch (_) { ok = false; }
    setStateValue("reply", {id: data.id, ok, token});
}
'''

_cookie_component = st.components.v2.component(
    "langace_browser_cookie", html='<span id="langace-cookie-marker" hidden></span>',
    js=COOKIE_JS,
)


def queue_cookie(action, token=None, expires=None):
    """Уникальный номер не позволяет принять ответ от старой операции."""
    st.session_state.browser_cookie_operation = {
        "id": secrets.token_hex(12), "action": action,
        "token": token, "expires": expires, "ttl": SESSION_TTL,
    }


def finish_cookie():
    """Ждём подтверждения браузера. При блокировке cookies вход остаётся обычным."""
    op = st.session_state.get("browser_cookie_operation")
    if op is None:
        return None
    result = _cookie_component(data=op, key="langace_cookie_bridge",
                               on_reply_change=lambda: None)
    reply = result.reply
    if not isinstance(reply, dict) or reply.get("id") != op["id"]:
        st.caption("Восстанавливаем сеанс…" if op["action"] == "read" else "Обновляем сеанс…")
        if st.button("Продолжить без сохранения входа", key="skip_browser_cookie"):
            st.session_state.pop("browser_cookie_operation", None)
            return {"action": op["action"], "ok": False, "token": None}
        st.stop()
    st.session_state.pop("browser_cookie_operation", None)
    return {"action": op["action"], "ok": bool(reply.get("ok")), "token": reply.get("token")}


def clear_login_state(message=None):
    """После выхода не читаем старую cookie из первоначального HTTP-запроса."""
    st.session_state.clear()
    st.session_state.browser_restore_done = True
    queue_cookie("clear")
    if message:
        st.session_state.auth_message = message
