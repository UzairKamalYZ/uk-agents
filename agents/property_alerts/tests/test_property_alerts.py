from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agents.property_alerts.filters import AlertFilter
from agents.property_alerts.monitor import PropertyAlertMonitor, format_alert
from agents.property_alerts.source import PineconeListingSource
from agents.property_alerts.store import AlertStore
from agents.property_alerts.chat import alert_chat_id, alert_sender
from core.src.messaging.telegram_producer import TelegramDeliveryError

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
    {"rooms": 2.0}, {"rooms": None},
    {"price": 2100.0}, {"price": None},
    {"city": "Leuven", "postcode": "3000"}, {"city": None, "postcode": None},
    {"type": "Garage"}, {"type": "Studio"},
    {"availability": "rented"},
])
def test_default_filter_rejects(overrides):
    assert not DEFAULT.matches(listing(**overrides))


@pytest.mark.parametrize("rooms", [3.0, 4.0, 6.0])
def test_three_or_more_bedrooms_match(rooms):
    assert DEFAULT.matches(listing(rooms=rooms))


def test_filter_accepts_other_spellings_of_a_city_and_house_like_types():
    assert DEFAULT.matches(listing(city="Gent", type="Villa"))
    assert DEFAULT.matches(listing(city="Antwerpen", type="House"))
    assert DEFAULT.matches(listing(city="Bruxelles"))
    assert DEFAULT.matches(listing(price=2000))


@pytest.mark.parametrize("site_type", ["Appartement", "appartement / flat", "Duplex", "Penthouse"])
def test_site_specific_apartment_words_match(site_type):
    assert DEFAULT.matches(listing(type=site_type))


@pytest.mark.parametrize("site_type", ["Woning", "Maison", "Huis", "Herenhuis", "Rijwoning"])
def test_site_specific_house_words_match(site_type):
    assert DEFAULT.matches(listing(type=site_type))


def test_type_comes_from_the_title_or_text_when_the_listing_has_none():
    assert DEFAULT.matches(listing(type=None, title="Spacious appartement with terrace"))
    assert DEFAULT.matches(listing(type=None, title="", text="Lovely house for rent in Gent."))
    assert not DEFAULT.matches(listing(type=None, title="Nice place", text="Property for rent."))


def test_a_type_the_alerts_dont_cover_is_rejected_even_if_the_title_says_house():
    assert not DEFAULT.matches(listing(type="Studio", title="Studio in a town house"))


@pytest.mark.parametrize("city, postcode", [
    ("Antwerpen-Berchem", None), ("Borgerhout", None), ("Gentbrugge", None),
    ("Bruxelles 1000", None), ("Gent (Sint-Amandsberg)", None), ("Some street name", "2018"),
    ("Malines", None), ("Nossegem", None),
])
def test_city_districts_other_spellings_and_postcodes_match(city, postcode):
    assert DEFAULT.matches(listing(city=city, postcode=postcode))


def test_a_city_that_only_starts_like_a_configured_one_does_not_match():
    assert not DEFAULT.matches(listing(city="Gentinnes", postcode="1450"))


def test_bedrooms_come_from_the_text_when_rooms_is_missing():
    assert DEFAULT.matches(listing(rooms=None, title="Apartment with 3 slaapkamers"))
    assert not DEFAULT.matches(listing(rooms=None, title="Apartment with 2 chambres"))
    assert DEFAULT.matches(listing(rooms=None, title="House with 4 bedrooms"))


def test_reject_reason_names_the_failing_criterion():
    assert DEFAULT.reject_reason(listing()) is None
    assert DEFAULT.reject_reason(listing(price=2500)) == "price"
    assert DEFAULT.reject_reason(listing(type="Garage")) == "type"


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


TODAY = datetime.now(timezone.utc).isoformat(timespec="seconds")
LAST_WEEK = "2020-01-01T08:00:00+00:00"


def test_first_check_alerts_todays_listings_but_not_the_older_backlog(tmp_path):
    source = FakeSource({
        "crawl-old": listing(crawled_at=LAST_WEEK, url="https://example.test/old"),
        "crawl-today": listing(crawled_at=TODAY, url="https://example.test/today"),
        "crawl-today-2bed": listing(crawled_at=TODAY, rooms=2.0),
    })
    sent: list[str] = []
    with PropertyAlertMonitor(send=sent.append, source=source, store=AlertStore(tmp_path / "a.db"),
                              alert_filter=DEFAULT, interval_minutes=15) as monitor:
        assert monitor.check() == 1
        assert "https://example.test/today" in sent[0]
        assert monitor.check() == 0


def test_a_first_version_baseline_is_redone_so_todays_listings_are_alerted(tmp_path):
    store = AlertStore(tmp_path / "a.db")
    # what the first version stored: every id seen, at the baseline time, and no matches
    with store._conn:
        store._conn.executemany("INSERT INTO seen (id, first_seen) VALUES (?, ?)",
                                [("crawl-old", TODAY), ("crawl-today", TODAY)])
        store._conn.execute("INSERT INTO meta (key, value) VALUES ('baselined', ?)", (TODAY,))
    source = FakeSource({"crawl-old": listing(crawled_at=LAST_WEEK),
                         "crawl-today": listing(crawled_at=TODAY, url="https://example.test/today")})
    sent: list[str] = []
    with PropertyAlertMonitor(send=sent.append, source=source, store=store,
                              alert_filter=DEFAULT, interval_minutes=15) as monitor:
        assert monitor.check() == 1
        assert "https://example.test/today" in sent[0]
        assert monitor.check() == 0


def test_report_counts_todays_listings_by_outcome(tmp_path):
    source = FakeSource({
        "crawl-a": listing(crawled_at=TODAY),
        "crawl-b": listing(crawled_at=TODAY, type="Garage"),
        "crawl-c": listing(crawled_at=TODAY, price=5000),
        "crawl-d": listing(crawled_at=LAST_WEEK),
    })
    with PropertyAlertMonitor(send=lambda t: None, source=source, store=AlertStore(tmp_path / "a.db"),
                              alert_filter=DEFAULT, interval_minutes=15) as monitor:
        report = monitor.report()
    assert "Listings in the index: 4, indexed today: 3" in report
    assert "matched      1" in report and "type         1" in report and "price        1" in report
    assert "Garage (1)" in report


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
    assert "1 new listing matches your search" in sent[0]
    assert "📍 Brussels: 1 new listing\n" in sent[0]
    assert "https://example.test/new" in sent[0]
    assert "Found today: 1 (Brussels 1)" in sent[0]
    assert monitor.check() == 0
    assert len(sent) == 1


def test_many_new_listings_send_the_count_and_the_three_cheapest(setup):
    monitor, source, sent = setup
    monitor.check()
    for n, price in enumerate([1900, 1200, 1700, 1500, 1950]):
        source.listings[f"crawl-{n}"] = listing(price=price, url=f"https://example.test/{price}")
    monitor.check()
    text = sent[0]
    assert len(sent) == 1
    assert "5 new listings match your search" in text
    assert "📍 Brussels: 5 new listings · the 3 cheapest:" in text
    # cheapest first, numbered; the two dearest are left out
    assert text.index("1. ") < text.index("https://example.test/1200") < text.index("2. ") \
        < text.index("https://example.test/1500") < text.index("3. ") < text.index("https://example.test/1700")
    assert "https://example.test/1900" not in text and "https://example.test/1950" not in text
    assert "Found today: 5 (Brussels 5)" in text


def test_a_city_with_three_or_fewer_shows_them_all_without_saying_cheapest(setup):
    monitor, source, sent = setup
    monitor.check()
    for price in (1800, 1300):
        source.listings[f"crawl-{price}"] = listing(price=price, url=f"https://example.test/{price}")
    monitor.check()
    assert "📍 Brussels: 2 new listings\n1. " in sent[0]
    assert "https://example.test/1300" in sent[0] and "https://example.test/1800" in sent[0]


def test_top_per_city_is_configurable(tmp_path):
    source = FakeSource({})
    sent: list[str] = []
    with PropertyAlertMonitor(send=sent.append, source=source, store=AlertStore(tmp_path / "a.db"),
                              alert_filter=DEFAULT, interval_minutes=15, top_per_city=1) as monitor:
        monitor.check()
        for price in (1800, 1300):
            source.listings[f"crawl-{price}"] = listing(price=price, url=f"https://example.test/{price}")
        monitor.check()
    assert "📍 Brussels: 2 new listings · the cheapest:" in sent[0]
    assert "https://example.test/1800" not in sent[0]


def test_the_alert_gives_each_city_its_count_and_cheapest_and_a_zero_for_the_rest(setup):
    monitor, source, sent = setup
    monitor.check()
    source.listings["crawl-g"] = listing(city="Gent", postcode="9000", url="https://example.test/ghent")
    for n, price in enumerate([1800, 1300, 1600]):
        source.listings[f"crawl-z{n}"] = listing(city="Zaventem", postcode="1930", price=price,
                                                 url=f"https://example.test/zaventem-{price}")
    for n, price in enumerate([1900, 1100, 1500, 1700]):
        source.listings[f"crawl-a{n}"] = listing(city="Antwerpen", postcode="2000", price=price,
                                                 url=f"https://example.test/antwerp-{price}")
    monitor.check()
    text = sent[0]
    assert "8 new listings match your search" in text
    # most listings first, each with its own cheapest
    assert text.index("📍 Antwerp: 4 new listings · the 3 cheapest:") < text.index("📍 Zaventem: 3 new listings")
    assert text.index("📍 Zaventem: 3 new listings") < text.index("📍 Ghent: 1 new listing\n")
    assert all(f"https://example.test/antwerp-{p}" in text for p in (1100, 1500, 1700))
    assert "https://example.test/antwerp-1900" not in text
    assert all(f"https://example.test/zaventem-{p}" in text for p in (1300, 1600, 1800))
    assert "https://example.test/ghent" in text
    assert "📍 Brussels: 0 · Mechelen: 0" in text
    assert "Found today: 8 (Antwerp 4 · Zaventem 3 · Ghent 1)" in text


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
    text = format_alert({"Brussels": [listing()]}, {"Brussels": 1}, ["Brussels", "Ghent"], DEFAULT.describe())
    assert "📍 Ghent: 0" in text
    assert "Apartment for rent in 1050 Ixelles" in text
    assert "3 bed · 95 m² · 1,450 EUR" in text
    assert "Brussels, Antwerp" in text


# --- alert chat --------------------------------------------------------------

def _sessions_db(path, turns):
    """A real SESSION_DB_FILE, written by the project's SessionManager."""
    from langchain_core.messages import AIMessage, HumanMessage
    from core.src.model.session_manager import SessionManager
    store = SessionManager(path)
    for agent, session_id in turns:
        store.append(agent, session_id, [HumanMessage(content="hi"), AIMessage(content="hello")])
    store.close()
    return path


def test_alerts_go_to_the_telegram_chat_that_last_talked_to_the_bot(tmp_path):
    db = _sessions_db(tmp_path / "sessions.db", [
        ("orchestrator", "111"),                                       # older Telegram chat
        ("orchestrator", "-100222"),                                   # latest Telegram chat (a group)
        ("orchestrator", "6f1c2b9e-4d3a-4c55-9a77-0d3e8f1b2c3d"),      # a REST / Streamlit session
        ("property_agent", "999"),                                     # an agent's own history
    ])
    producer = MagicMock()
    alert_sender(producer, lambda: alert_chat_id("", db))("hello")
    producer.send.assert_called_once_with("hello", chat_id="-100222")


def test_a_configured_chat_id_wins(tmp_path):
    db = _sessions_db(tmp_path / "sessions.db", [("orchestrator", "111")])
    assert alert_chat_id("42", db) == "42"


def test_without_any_chat_the_alert_waits(tmp_path):
    producer = MagicMock()
    send = alert_sender(producer, lambda: alert_chat_id("", tmp_path / "missing.db"))
    with pytest.raises(TelegramDeliveryError, match="send the bot a message"):
        send("hello")
    producer.send.assert_not_called()


# --- entrypoint --------------------------------------------------------------

def test_source_needs_pinecone_settings(monkeypatch):
    monkeypatch.setattr("agents.property_alerts.source.Config.PINECONE_API_KEY", "")
    with pytest.raises(ValueError, match="PINECONE_API_KEY"):
        PineconeListingSource()


def test_unconfigured_service_stays_idle_instead_of_exiting(monkeypatch):
    from agents.property_alerts import main as entry
    monkeypatch.setattr("core.src.messaging.telegram_producer.Config.TELEGRAM_BOT_TOKEN", "")
    services = []
    monkeypatch.setattr(entry, "run_service", lambda service, name: services.append(service))
    entry.main([])
    assert len(services) == 1 and isinstance(services[0], entry._Idle)


def test_unconfigured_once_exits(monkeypatch):
    from agents.property_alerts import main as entry
    monkeypatch.setattr("core.src.messaging.telegram_producer.Config.TELEGRAM_BOT_TOKEN", "")
    with pytest.raises(SystemExit):
        entry.main(["--once"])


# --- greeting ----------------------------------------------------------------

def test_start_sends_a_greeting_before_checking(setup):
    monitor, _, sent = setup
    monitor.stop()          # start() greets, then the loop exits at once
    monitor.start()
    assert len(sent) == 1
    assert "Property Alert Agent" in sent[0]
    assert "3+ bed" in sent[0] and "every 15 min" in sent[0]


def test_a_failed_greeting_does_not_stop_the_monitor(tmp_path):
    def down(text):
        raise TelegramDeliveryError("down")

    with PropertyAlertMonitor(send=down, source=FakeSource({}), store=AlertStore(tmp_path / "a.db"),
                              alert_filter=DEFAULT, interval_minutes=15) as monitor:
        monitor.stop()
        monitor.start()   # no exception


def test_greeting_is_retried_until_delivered(tmp_path):
    attempts: list[str] = []

    def no_chat_at_first(text):
        attempts.append(text)
        if len(attempts) == 1:
            raise TelegramDeliveryError("no Telegram chat yet")

    monitor = PropertyAlertMonitor(send=no_chat_at_first, source=FakeSource({}),
                                   store=AlertStore(tmp_path / "a.db"), alert_filter=DEFAULT,
                                   interval_minutes=15)
    monitor._stopped.wait = lambda timeout: monitor.stop()   # one loop iteration
    monitor.start()
    monitor.close()
    greetings = [t for t in attempts if "Property Alert Agent" in t]
    assert len(greetings) == 2          # failed at start, delivered on the next check


def test_when_the_filter_changes_todays_unmatched_listings_are_checked_again(tmp_path):
    source = FakeSource({})
    sent: list[str] = []
    store = AlertStore(tmp_path / "a.db")
    narrow = AlertFilter.parse("both", "5", "2000", "Brussels")
    with PropertyAlertMonitor(send=sent.append, source=source, store=store,
                              alert_filter=narrow, interval_minutes=15) as monitor:
        monitor.check()
        source.listings["crawl-4bed"] = listing(rooms=4.0, crawled_at=TODAY, url="https://example.test/4bed")
        monitor.check()
    assert sent == []          # a 4-bed didn't match "5 or more"

    store = AlertStore(tmp_path / "a.db")
    wider = AlertFilter.parse("both", "3", "2000", "Brussels")
    with PropertyAlertMonitor(send=sent.append, source=source, store=store,
                              alert_filter=wider, interval_minutes=15) as monitor:
        assert monitor.check() == 1
        assert "https://example.test/4bed" in sent[0]
        assert monitor.check() == 0   # re-checked once, not on every check


def test_a_store_without_a_recorded_filter_rechecks_today_but_not_the_backlog(tmp_path):
    store = AlertStore(tmp_path / "a.db")
    source = FakeSource({
        "crawl-old-4bed": listing(rooms=4.0, crawled_at=LAST_WEEK, url="https://example.test/old"),
        "crawl-today-4bed": listing(rooms=4.0, crawled_at=TODAY, url="https://example.test/today"),
    })
    # what the previous version left behind: both ids seen today, no match, no filter recorded
    store.baseline(["crawl-old-4bed"])
    store.record(["crawl-today-4bed"], {})
    sent: list[str] = []
    with PropertyAlertMonitor(send=sent.append, source=source, store=store,
                              alert_filter=DEFAULT, interval_minutes=15) as monitor:
        assert monitor.check() == 1
    assert "https://example.test/today" in sent[0] and "https://example.test/old" not in sent[0]
