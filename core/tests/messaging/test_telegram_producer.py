from unittest.mock import MagicMock

import pytest
import requests

from core.src.messaging.telegram_producer import (MAX_MESSAGE_CHARS, TelegramDeliveryError,
                                                  TelegramProducer, split_message)
from core.src.output_guard import WITHHELD_REPLY


def fake_session(*bodies):
    """A requests.Session whose posts answer with these JSON bodies, in turn."""
    session = MagicMock()
    responses = []
    for body in bodies or ({"ok": True, "result": {"message_id": 1}},):
        response = MagicMock()
        response.json.return_value = body
        responses.append(response)
    session.post.side_effect = responses
    return session


def sent(session) -> list[dict]:
    return [call.kwargs["json"] for call in session.post.call_args_list]


def test_send_posts_to_the_default_chat_and_returns_the_message_id():
    session = fake_session({"ok": True, "result": {"message_id": 77}})
    assert TelegramProducer(token="T", default_chat_id="42", session=session).send("hello") == [77]
    assert session.post.call_args.args[0] == "https://api.telegram.org/botT/sendMessage"
    payload = sent(session)[0]
    assert payload["chat_id"] == "42" and payload["text"] == "hello"
    assert payload["disable_notification"] is False and "parse_mode" not in payload


def test_a_chat_given_to_send_wins_over_the_default():
    session = fake_session()
    TelegramProducer(token="T", default_chat_id="42", session=session).send("hi", chat_id="@mychannel")
    assert sent(session)[0]["chat_id"] == "@mychannel"


def test_send_options_reach_telegram():
    session = fake_session()
    TelegramProducer(token="T", session=session).send("<b>hi</b>", chat_id=1, parse_mode="HTML",
                                                      silent=True, link_preview=False)
    payload = sent(session)[0]
    assert payload["parse_mode"] == "HTML" and payload["disable_notification"] is True
    assert payload["link_preview_options"] == {"is_disabled": True}


def test_send_without_any_chat_is_a_usage_error():
    with pytest.raises(ValueError, match="chat_id"):
        TelegramProducer(token="T", session=fake_session()).send("hello")


def test_a_long_message_is_split_at_line_breaks():
    line = "x" * 100
    text = "\n".join([line] * 90)                     # ~9 000 characters
    session = fake_session(*[{"ok": True, "result": {"message_id": n}} for n in range(3)])
    ids = TelegramProducer(token="T", default_chat_id=1, session=session).send(text)
    pieces = [p["text"] for p in sent(session)]
    assert ids == [0, 1, 2]
    assert all(len(p) <= MAX_MESSAGE_CHARS for p in pieces)
    assert "\n".join(pieces) == text


def test_split_message_cuts_a_line_without_breaks():
    assert split_message("a" * 10, limit=4) == ["aaaa", "aaaa", "aa"]
    assert split_message("") == [""]


def test_tool_call_markup_is_scrubbed_before_sending():
    session = fake_session(*[{"ok": True, "result": {}}] * 2)
    producer = TelegramProducer(token="T", default_chat_id=1, session=session)
    producer.send('Done <function_calls><invoke name="x"></invoke></function_calls>')
    producer.send('<function_calls><invoke name="x"></invoke></function_calls>')
    assert sent(session)[0]["text"] == "Done"
    assert sent(session)[1]["text"] == WITHHELD_REPLY


def test_a_rate_limit_is_waited_out_once():
    session = fake_session({"ok": False, "error_code": 429, "parameters": {"retry_after": 3}},
                           {"ok": True, "result": {"message_id": 5}})
    waits = []
    producer = TelegramProducer(token="T", default_chat_id=1, session=session, sleep=waits.append)
    assert producer.send("hello") == [5]
    assert waits == [3]


def test_a_second_rate_limit_raises():
    limited = {"ok": False, "error_code": 429, "description": "Too Many Requests",
               "parameters": {"retry_after": 1}}
    producer = TelegramProducer(token="T", default_chat_id=1, session=fake_session(limited, limited),
                                sleep=lambda s: None)
    with pytest.raises(TelegramDeliveryError, match="Too Many Requests"):
        producer.send("hello")


def test_send_raises_when_telegram_refuses():
    session = fake_session({"ok": False, "description": "Bad Request: chat not found"})
    with pytest.raises(TelegramDeliveryError, match="chat not found"):
        TelegramProducer(token="T", default_chat_id=1, session=session).send("hello")


def test_an_error_never_contains_the_token():
    session = MagicMock()
    session.post.side_effect = requests.ConnectionError("https://api.telegram.org/botSECRET/sendMessage")
    with pytest.raises(TelegramDeliveryError) as info:
        TelegramProducer(token="SECRET", default_chat_id=1, session=session).send("hello")
    assert "SECRET" not in str(info.value)


def test_the_bot_token_is_required(monkeypatch):
    monkeypatch.setattr("core.src.messaging.telegram_producer.Config.TELEGRAM_BOT_TOKEN", "")
    with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN"):
        TelegramProducer()


def test_the_bot_token_comes_from_config(monkeypatch):
    monkeypatch.setattr("core.src.messaging.telegram_producer.Config.TELEGRAM_BOT_TOKEN", "FROMENV")
    session = fake_session()
    with TelegramProducer(default_chat_id=1, session=session) as producer:
        producer.send("hi")
    assert "botFROMENV" in session.post.call_args.args[0]
    session.close.assert_called_once()
