"""
Pushes alert messages to a Telegram chat through the project's bot (Bot API sendMessage).

The chat is PROPERTY_ALERT_TELEGRAM_CHAT_ID when set. Otherwise it is the Telegram chat
that most recently talked to the bot: the Telegram client keeps each chat's conversation
in SESSION_DB_FILE under its numeric chat id, so no extra setting is needed — the alerts
go to whoever uses the bot (the owner). Until someone has messaged the bot, sends fail
and the alerts wait.
"""
import logging
import re
import sqlite3
from pathlib import Path

import requests

from core.src.config.config import Config

logger = logging.getLogger(__name__)

API_URL = "https://api.telegram.org/bot{token}/sendMessage"
MAX_MESSAGE_CHARS = 4096   # Telegram's limit

_CONVERSATION_KEY = "orchestrator"            # orchestrator/conversation.py stores turns under it
_TELEGRAM_CHAT_ID = re.compile(r"^-?\d+$")    # REST and Streamlit sessions are UUIDs


class TelegramDeliveryError(RuntimeError):
    """Telegram did not accept the message (or there is no chat to send it to yet)."""


def latest_telegram_chat(db_file: str | Path) -> str | None:
    """The Telegram chat id that most recently talked to the bot, from the session history."""
    path = Path(db_file)
    if not path.exists():
        return None
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
            rows = conn.execute(
                "SELECT session_id FROM messages WHERE agent = ? "
                "GROUP BY session_id ORDER BY MAX(id) DESC",
                (_CONVERSATION_KEY,),
            ).fetchall()
    except sqlite3.Error as exc:
        logger.warning("[property_alerts] could not read %s: %s", path, exc)
        return None
    return next((sid for (sid,) in rows if _TELEGRAM_CHAT_ID.match(sid)), None)


class TelegramProducer:

    def __init__(self, token: str | None = None, chat_id: str | None = None,
                 session_db: str | Path | None = None,
                 session: requests.Session | None = None, timeout: float = 20):
        self._token = token if token is not None else Config.TELEGRAM_BOT_TOKEN
        if not self._token:
            raise ValueError("TELEGRAM_BOT_TOKEN must be set")
        self._chat_id = chat_id if chat_id is not None else Config.PROPERTY_ALERT_TELEGRAM_CHAT_ID
        self._session_db = session_db or Config.SESSION_DB_FILE
        self._session = session or requests.Session()
        self._timeout = timeout

    def chat_id(self) -> str | None:
        return self._chat_id or latest_telegram_chat(self._session_db)

    def send(self, text: str) -> None:
        """Raises TelegramDeliveryError if the message was not delivered."""
        chat_id = self.chat_id()
        if not chat_id:
            raise TelegramDeliveryError("no Telegram chat yet — send the bot a message once")
        try:
            response = self._session.post(
                API_URL.format(token=self._token),
                json={"chat_id": chat_id, "text": text[:MAX_MESSAGE_CHARS]},
                timeout=self._timeout,
            )
            body = response.json()
        except (requests.RequestException, ValueError) as exc:
            # str(exc) can hold the URL, and the URL holds the token — never log it
            raise TelegramDeliveryError(f"Telegram request failed ({type(exc).__name__})") from None
        if not body.get("ok"):
            raise TelegramDeliveryError(f"Telegram refused the message: {body.get('description', response.status_code)}")
        logger.info("[property_alerts] message delivered to Telegram chat %s", chat_id)

    def close(self) -> None:
        self._session.close()
