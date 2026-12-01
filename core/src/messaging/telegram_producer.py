"""
core/src/messaging/telegram_producer.py — posts messages to Telegram through the project's bot.

Its only job is delivery: it knows nothing about who uses it or what the messages say.
Any agent, service or script can post to a chat:

    from core.src.messaging.telegram_producer import TelegramProducer

    with TelegramProducer(default_chat_id="123456789") as telegram:
        telegram.send("Backup finished ✅")
        telegram.send("Something for another chat", chat_id="-1001234567890")

- The bot token is TELEGRAM_BOT_TOKEN unless one is passed.
- Text is scrubbed of tool-call markup (core/src/output_guard.py) before it leaves, as on
  every outbound path, so an LLM's answer can be posted as it is.
- A message over Telegram's 4096-character limit is sent as several, split at line breaks.
- When Telegram asks to slow down (429), the send waits as told and tries again.
- Failures raise TelegramDeliveryError; the bot token never appears in an error or a log.

It has no state beyond an HTTP session, so it can later be put behind a small standalone
service (an HTTP endpoint or a queue consumer) without change.
"""
import logging
import time
from collections.abc import Callable

import requests

from core.src.config.config import Config
from core.src.output_guard import WITHHELD_REPLY, scrub

logger = logging.getLogger(__name__)

API_URL = "https://api.telegram.org/bot{token}/{method}"
MAX_MESSAGE_CHARS = 4096      # Telegram's limit per message
MAX_RETRY_AFTER_SECONDS = 60  # wait at most this long when Telegram says "too many requests"


class TelegramDeliveryError(RuntimeError):
    """Telegram did not accept the message, or could not be reached."""


def split_message(text: str, limit: int = MAX_MESSAGE_CHARS) -> list[str]:
    """Pieces of at most `limit` characters, cut at a line break (else a space) where possible."""
    pieces = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit + 1)
        if cut <= 0:
            cut = text.rfind(" ", 0, limit + 1)
        if cut <= 0:
            cut = limit
        pieces.append(text[:cut].rstrip())
        text = text[cut:].lstrip("\n ")
    if text or not pieces:
        pieces.append(text)
    return pieces


class TelegramProducer:
    """
    token           : bot token; None → TELEGRAM_BOT_TOKEN
    default_chat_id : chat used when send() is given none (a user, group or channel id, or
                      "@channelusername")
    session         : requests.Session to use (tests pass a fake)
    """

    def __init__(self, token: str | None = None, default_chat_id: str | int | None = None,
                 session: requests.Session | None = None, timeout: float = 20,
                 sleep: Callable[[float], None] = time.sleep):
        self._token = token if token is not None else Config.TELEGRAM_BOT_TOKEN
        if not self._token:
            raise ValueError("TELEGRAM_BOT_TOKEN must be set")
        self._default_chat_id = default_chat_id
        self._session = session or requests.Session()
        self._timeout = timeout
        self._sleep = sleep

    def send(self, text: str, chat_id: str | int | None = None, *, parse_mode: str | None = None,
             silent: bool = False, link_preview: bool = True) -> list[int]:
        """
        Post `text` to `chat_id` (or the default chat). Returns the Telegram message id of each
        message sent (several when the text was split). Raises TelegramDeliveryError.

        parse_mode   : None (plain text), "HTML" or "MarkdownV2" — the caller escapes the text;
                       a long formatted text is split at line breaks, so keep tags within a line
        silent       : deliver without a notification sound
        link_preview : let Telegram show a preview of the first link
        """
        chat = chat_id if chat_id is not None else self._default_chat_id
        if chat is None or str(chat).strip() == "":
            raise ValueError("no chat_id given and no default_chat_id set")
        cleaned = scrub(text)
        if cleaned.found:
            logger.warning("[telegram] message to chat %s contained tool-call markup %s — removed",
                           chat, sorted(cleaned.found))
        body = cleaned.text.strip() or WITHHELD_REPLY

        message_ids = []
        for piece in split_message(body):
            payload = {"chat_id": chat, "text": piece, "disable_notification": silent,
                       "link_preview_options": {"is_disabled": not link_preview}}
            if parse_mode:
                payload["parse_mode"] = parse_mode
            result = self._call("sendMessage", payload)
            message_ids.append(result.get("message_id"))
        logger.info("[telegram] %d message(s) delivered to chat %s", len(message_ids), chat)
        return message_ids

    def _call(self, method: str, payload: dict) -> dict:
        """One Bot API call; a 429 is retried once after the wait Telegram asks for."""
        for attempt in (1, 2):
            try:
                response = self._session.post(API_URL.format(token=self._token, method=method),
                                              json=payload, timeout=self._timeout)
                body = response.json()
            except (requests.RequestException, ValueError) as exc:
                # str(exc) can hold the URL, and the URL holds the token — never pass it on
                raise TelegramDeliveryError(f"Telegram request failed ({type(exc).__name__})") from None
            if body.get("ok"):
                return body.get("result") or {}
            retry_after = (body.get("parameters") or {}).get("retry_after")
            if (attempt == 1 and body.get("error_code") == 429 and retry_after is not None
                    and retry_after <= MAX_RETRY_AFTER_SECONDS):
                logger.warning("[telegram] rate limited — retrying in %ss", retry_after)
                self._sleep(retry_after)
                continue
            raise TelegramDeliveryError(
                f"Telegram refused the message: {body.get('description', response.status_code)}")
        raise AssertionError("unreachable")

    def close(self) -> None:
        self._session.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
