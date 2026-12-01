"""Pushes alert messages to a Telegram chat through the project's bot (Bot API sendMessage)."""
import logging

import requests

from core.src.config.config import Config

logger = logging.getLogger(__name__)

API_URL = "https://api.telegram.org/bot{token}/sendMessage"
MAX_MESSAGE_CHARS = 4096   # Telegram's limit


class TelegramDeliveryError(RuntimeError):
    """Telegram did not accept the message."""


class TelegramProducer:

    def __init__(self, token: str | None = None, chat_id: str | None = None,
                 session: requests.Session | None = None, timeout: float = 20):
        self._token = token if token is not None else Config.TELEGRAM_BOT_TOKEN
        self._chat_id = chat_id if chat_id is not None else Config.PROPERTY_ALERT_TELEGRAM_CHAT_ID
        if not self._token:
            raise ValueError("TELEGRAM_BOT_TOKEN must be set")
        if not self._chat_id:
            raise ValueError("PROPERTY_ALERT_TELEGRAM_CHAT_ID must be set (the chat that receives alerts)")
        self._session = session or requests.Session()
        self._timeout = timeout

    def send(self, text: str) -> None:
        """Raises TelegramDeliveryError if the message was not delivered."""
        try:
            response = self._session.post(
                API_URL.format(token=self._token),
                json={"chat_id": self._chat_id, "text": text[:MAX_MESSAGE_CHARS]},
                timeout=self._timeout,
            )
            body = response.json()
        except (requests.RequestException, ValueError) as exc:
            # str(exc) can hold the URL, and the URL holds the token — never log it
            raise TelegramDeliveryError(f"Telegram request failed ({type(exc).__name__})") from None
        if not body.get("ok"):
            raise TelegramDeliveryError(f"Telegram refused the message: {body.get('description', response.status_code)}")
        logger.info("[property_alerts] alert delivered to Telegram chat %s", self._chat_id)

    def close(self) -> None:
        self._session.close()
