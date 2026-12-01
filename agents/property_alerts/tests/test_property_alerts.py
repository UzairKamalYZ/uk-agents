from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from agents.property_alerts.filters import AlertFilter
from agents.property_alerts.monitor import PropertyAlertMonitor, format_alert
from agents.property_alerts.source import PineconeListingSource
from agents.property_alerts.store import AlertStore
from agents.property_alerts.telegram_producer import TelegramDeliveryError, TelegramProducer

DEFAULT = AlertFilter.parse("both", "3", "2000", "Brussels,Antwerp,Mechelen,Ghent,Zaventem")


def listing(**overrides) -> dict:
    meta = {"type": "Apartment", "rooms": 3.0, "price": 1450.0, "currency": "EUR", "city": "Ixelles",
            "postcode": "1050", "deal": "rent", "availability": "available", "site": "immoweb",
            "title": "Bright flat", "url": "https://example.test/1", "squareMeters": 95.0}
    meta.update(overrides)
    return meta


# --- filter ------------------------------------------------------------------

def test_default_filter_matches_a_three_bed_apartment_in_a_brussels_commune():
    assert DEFAULT.matches(listing())


@pytest.mark.parametrize("overrides", [
    {"rooms": 2.0}, {"rooms": 4.0}, {"rooms": None},
    {"price": 2100.0}, {"price": None},
    {"city": "Leuven"}, {"city": None},
    {"type": "Garage"}, {"type": "Studio"},
    {"availability": "rented"},
])
def test_default_filter_rejects(overrides):
    assert not DEFAULT.matches(listing(**overrides))


def test_filter_accepts_other_spellings_of_a_city_and_house_like_types():
    assert DEFAULT.matches(listing(city="Gent", type="Villa"))
    assert DEFAULT.matches(listing(city="Antwerpen", type="House"))
    assert DEFAULT.matches(listing(city="Bruxelles"))
    assert DEFAULT.matches(listing(price=2000))


def test_filter_types_house_only_rejects_apartments():
    houses = AlertFilter.parse("house", "3", "1500", "zaventem")
    assert houses.matches(listing(type="House", city="Zaventem", price=1500))
    assert not houses.matches(listing(type="Apartment", city="Zaventem", price=1400))
    assert not houses.matches(listing(type="House", city="Zaventem", price=1600))


def test_filter_rejects_an_unknown_type():
    with pytest.raises(ValueError):
        AlertFilter.parse("castle", "3", "", "")


def test_empty_settings_mean_any():
    anything = AlertFilter.parse("apartment", "", "", "")
    assert anything.matches(listing(rooms=None, price=None, city="Leuven"))


# --- store -------------------------------------------------------------------

def test_store_keeps_matches_until_alerted(tmp_path):
    with AlertStore(tmp_path / "a.db") as store:
        store.record(["a", "b"], {"a": {"url": "u"}}, when="2026-12-01T10:00:00+00:00")
        assert store.seen_ids() == {"a", "b"}
        assert store.pending() == {"a": {"url": "u"}}
        store.mark_alerted(["a"])
        assert store.pending() == {}
        assert store.count_found_since("2026-12-01T00:00:00+00:00") == 1
        assert store.count_found_since("2026-12-02T00:00:00+00:00") == 0


# --- source ------------------------------------------------------------------

def test_source_lists_crawler_ids_and_fetches_metadata_in_batches():
    index = MagicMock()
    index.list.return_value = iter([["crawl-1", "crawl-2"], ["crawl-3"]])
    index.fetch.side_effect = lambda ids: SimpleNamespace(
        vectors={i: SimpleNamespace(metadata={"url": i}) for i in ids})
    source = PineconeListingSource(index)
    assert source.list_ids() == ["crawl-1", "crawl-2", "crawl-3"]
    index.list.assert_called_once_with(prefix="crawl-")
    ids = [f"crawl-{n}" for n in range(250)]
    assert len(source.fetch(ids)) == 250
    assert index.fetch.call_count == 3


def test_source_reads_list_response_pages():
    index = MagicMock()
    index.list.return_value = iter([SimpleNamespace(vectors=[SimpleNamespace(id="crawl-a"),
                                                             SimpleNamespace(id="crawl-b")])])
    assert PineconeListingSource(index).list_ids() == ["crawl-a", "crawl-b"]


# --- monitor -----------------------------------------------------------------

class FakeSource:
    def __init__(self, listings: dict[str, dict]):
        self.listings = listings

    def list_ids(self):
        return list(self.listings)

    def fetch(self, ids):
        return {i: self.listings[i] for i in ids if i in self.listings}


@pytest.fixture
def setup(tmp_path):
    source = FakeSource({"crawl-old": listing(url="https://example.test/old")})
    sent: list[str] = []
    monitor = PropertyAlertMonitor(send=sent.append, source=source, store=AlertStore(tmp_path / "a.db"),
                                   alert_filter=DEFAULT, interval_minutes=15, timezone_name="Europe/Brussels")
    yield monitor, source, sent
    monitor.close()


def test_first_check_records_the_backlog_without_alerting(setup):
    monitor, _, sent = setup
    assert monitor.check() == 0
    assert sent == []
    assert monitor.check() == 0


def test_a_new_matching_listing_is_alerted_once(setup):
    monitor, source, sent = setup
    monitor.check()
    source.listings["crawl-new"] = listing(url="https://example.test/new")
    source.listings["crawl-skip"] = listing(rooms=1.0, url="https://example.test/skip")
    assert monitor.check() == 1
    assert len(sent) == 1
    assert "New listing matching your search" in sent[0]
    assert "https://example.test/new" in sent[0]
    assert "1 matching listing found today" in sent[0]
    assert monitor.check() == 0
    assert len(sent) == 1


def test_many_new_listings_send_the_count_and_the_cheapest(setup):
    monitor, source, sent = setup
    monitor.check()
    for n, price in enumerate([1900, 1200, 1700]):
        source.listings[f"crawl-{n}"] = listing(price=price, url=f"https://example.test/{price}")
    monitor.check()
    assert len(sent) == 1
    assert "3 new listings match your search" in sent[0]
    assert "https://example.test/1200" in sent[0]
    assert "https://example.test/1900" not in sent[0]
    assert "3 matching listings found today" in sent[0]


def test_a_failed_delivery_is_retried_next_check(tmp_path):
    source = FakeSource({})
    attempts: list[str] = []

    def flaky(text):
        attempts.append(text)
        if len(attempts) == 1:
            raise TelegramDeliveryError("down")

    with PropertyAlertMonitor(send=flaky, source=source, store=AlertStore(tmp_path / "a.db"),
                              alert_filter=DEFAULT, interval_minutes=15) as monitor:
        monitor.check()
        source.listings["crawl-new"] = listing()
        assert monitor.check() == 0
        assert monitor.check() == 1
        assert len(attempts) == 2


def test_today_starts_at_local_midnight(setup):
    monitor, _, _ = setup
    # 23:30 UTC on Nov 30 is already Dec 1 in Brussels (UTC+1)
    now = datetime(2026, 11, 30, 23, 30, tzinfo=timezone.utc)
    assert monitor._start_of_today_utc(now) == "2026-11-30T23:00:00+00:00"


def test_format_alert_shows_details():
    text = format_alert([listing()], 1, DEFAULT.describe())
    assert "Apartment for rent in 1050 Ixelles" in text
    assert "3 bed · 95 m² · 1,450 EUR" in text
    assert "Brussels, Antwerp" in text


# --- telegram producer -------------------------------------------------------

def test_producer_posts_to_the_chat():
    session = MagicMock()
    session.post.return_value.json.return_value = {"ok": True}
    TelegramProducer(token="T", chat_id="42", session=session).send("hello")
    url = session.post.call_args.args[0]
    assert url == "https://api.telegram.org/botT/sendMessage"
    assert session.post.call_args.kwargs["json"] == {"chat_id": "42", "text": "hello"}


def test_producer_raises_when_telegram_refuses():
    session = MagicMock()
    session.post.return_value.json.return_value = {"ok": False, "description": "chat not found"}
    with pytest.raises(TelegramDeliveryError, match="chat not found"):
        TelegramProducer(token="T", chat_id="42", session=session).send("hello")


def test_producer_error_never_contains_the_token():
    session = MagicMock()
    session.post.side_effect = requests.ConnectionError("https://api.telegram.org/botSECRET/sendMessage")
    with pytest.raises(TelegramDeliveryError) as info:
        TelegramProducer(token="SECRET", chat_id="42", session=session).send("hello")
    assert "SECRET" not in str(info.value)


def test_producer_needs_a_chat_id():
    with pytest.raises(ValueError, match="PROPERTY_ALERT_TELEGRAM_CHAT_ID"):
        TelegramProducer(token="T", chat_id="")


# --- entrypoint --------------------------------------------------------------

def test_source_needs_pinecone_settings(monkeypatch):
    monkeypatch.setattr("agents.property_alerts.source.Config.PINECONE_API_KEY", "")
    with pytest.raises(ValueError, match="PINECONE_API_KEY"):
        PineconeListingSource()


def test_unconfigured_service_stays_idle_instead_of_exiting(monkeypatch):
    from agents.property_alerts import main as entry
    monkeypatch.setattr("agents.property_alerts.telegram_producer.Config.PROPERTY_ALERT_TELEGRAM_CHAT_ID", "")
    services = []
    monkeypatch.setattr(entry, "run_service", lambda service, name: services.append(service))
    entry.main([])
    assert len(services) == 1 and isinstance(services[0], entry._Idle)


def test_unconfigured_once_exits(monkeypatch):
    from agents.property_alerts import main as entry
    monkeypatch.setattr("agents.property_alerts.telegram_producer.Config.PROPERTY_ALERT_TELEGRAM_CHAT_ID", "")
    with pytest.raises(SystemExit):
        entry.main(["--once"])


# --- greeting ----------------------------------------------------------------

def test_start_sends_a_greeting_before_checking(setup):
    monitor, _, sent = setup
    monitor.stop()          # start() greets, then the loop exits at once
    monitor.start()
    assert len(sent) == 1
    assert "Property Alert Agent" in sent[0]
    assert "3 bed" in sent[0] and "every 15 min" in sent[0]


def test_a_failed_greeting_does_not_stop_the_monitor(tmp_path):
    def down(text):
        raise TelegramDeliveryError("down")

    with PropertyAlertMonitor(send=down, source=FakeSource({}), store=AlertStore(tmp_path / "a.db"),
                              alert_filter=DEFAULT, interval_minutes=15) as monitor:
        monitor.stop()
        monitor.start()   # no exception
