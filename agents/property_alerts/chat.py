"""
Which Telegram chat receives the property alerts.

PROPERTY_ALERT_TELEGRAM_CHAT_ID when set. Otherwise the Telegram chat that most recently
talked to the bot: the Telegram client keeps each chat's conversation in SESSION_DB_FILE
under its numeric chat id, so no extra setting is needed — the alerts go to whoever uses
the bot (the owner). Until someone has messaged the bot there is no chat, and alerts wait.
"""
import logging
import re
import sqlite3
from collections.abc import Callable
from pathlib import Path

from core.src.config.config import Config
from core.src.messaging.telegram_producer import TelegramDeliveryError, TelegramProducer

logger = logging.getLogger(__name__)

_CONVERSATION_KEY = "orchestrator"            # orchestrator/conversation.py stores turns under it
_TELEGRAM_CHAT_ID = re.compile(r"^-?\d+$")    # REST and Streamlit sessions are UUIDs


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


def alert_chat_id(configured: str | None = None, session_db: str | Path | None = None) -> str | None:
    configured = Config.PROPERTY_ALERT_TELEGRAM_CHAT_ID if configured is None else configured
    return configured or latest_telegram_chat(session_db or Config.SESSION_DB_FILE)


def alert_sender(producer: TelegramProducer, resolve: Callable[[], str | None] = alert_chat_id
                 ) -> Callable[[str], None]:
    """send(text) for the monitor: posts to the alert chat, raises if there is none yet."""
    def send(text: str) -> None:
        chat_id = resolve()
        if not chat_id:
            raise TelegramDeliveryError("no Telegram chat yet — send the bot a message once")
        producer.send(text, chat_id=chat_id)
    return send
