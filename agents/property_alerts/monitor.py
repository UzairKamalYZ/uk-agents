"""
agents/property_alerts/monitor.py — watches the crawler's Pinecone index and alerts on Telegram.

On start it sends a greeting, then every PROPERTY_ALERT_INTERVAL_MINUTES:
  1. list the listing ids in the index and keep those never seen before (AlertStore);
  2. fetch their metadata and keep the ones the AlertFilter matches;
  3. send ONE Telegram message, city by city: how many new matches each city has, with
     its PROPERTY_ALERT_TOP_PER_CITY (3) cheapest in full; the cities with none get a 0;
     then today's counts per city.

The first check records the listings indexed before today as seen — no alert for the
backlog — and checks today's against the filter like new ones.
A match is kept until its alert is delivered, so a failed send is retried next check.
"""
import logging
import threading
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from core.src.config.config import Config
from .filters import AlertFilter
from .source import PineconeListingSource
from .store import AlertStore

logger = logging.getLogger(__name__)


def _fmt_number(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:,.0f}" if number.is_integer() else f"{number:,.2f}"


def _price(meta: dict) -> float:
    try:
        return float(meta.get("price"))
    except (TypeError, ValueError):
        return float("inf")


def format_listing(meta: dict) -> str:
    """A few lines about one listing: what, where, size, price, link."""
    kind = meta.get("type") or "Property"
    deal = {"rent": " for rent", "sale": " for sale"}.get(meta.get("deal") or "", "")
    where = meta.get("city") or "unknown location"
    if meta.get("postcode"):
        where = f"{meta['postcode']} {where}"
    lines = [f"{kind}{deal} in {where}"]
    if meta.get("title"):
        lines.append(str(meta["title"]))
    facts = []
    if meta.get("rooms") is not None:
        facts.append(f"{_fmt_number(meta['rooms'])} bed")
    if meta.get("squareMeters") is not None:
        facts.append(f"{_fmt_number(meta['squareMeters'])} m²")
    if meta.get("price") is not None:
        facts.append(f"{_fmt_number(meta['price'])} {meta.get('currency') or ''}".strip())
    if facts:
        lines.append(" · ".join(facts))
    if meta.get("site"):
        lines.append(f"Source: {meta['site']}")
    if meta.get("url"):
        lines.append(str(meta["url"]))
    return "\n".join(lines)


def _plural(n: int, word: str = "listing") -> str:
    return f"{n} new {word}{'s' if n != 1 else ''}"


def format_alert(by_city: dict[str, list[dict]], today_by_city: dict[str, int],
                 cities: list[str], criteria: str, top: int = 3) -> str:
    """
    by_city       : city → metadata of its new matching listings (at least one city non-empty)
    today_by_city : city → matches found today, these included
    cities        : every city watched, in the configured order (a city without news shows 0)
    top           : how many listings each city shows in full, cheapest first
    """
    total = sum(len(found) for found in by_city.values())
    header = ("🏠 1 new listing matches your search" if total == 1
              else f"🏠 {total} new listings match your search")
    # Cities with news first, most listings first; then the configured order
    order = {city: n for n, city in enumerate(cities)}
    with_news = sorted((c for c, found in by_city.items() if found),
                       key=lambda c: (-len(by_city[c]), order.get(c, len(order)), c))
    sections = []
    for city in with_news:
        found = sorted(by_city[city], key=_price)
        shown = found[:max(top, 1)]
        title = f"📍 {city}: {_plural(len(found))}"
        if len(found) > len(shown):
            title += f" · the {len(shown)} cheapest:" if len(shown) > 1 else " · the cheapest:"
        if len(shown) == 1:
            sections.append(f"{title}\n{format_listing(shown[0])}")
        else:
            listings = "\n\n".join(f"{n}. {format_listing(meta)}" for n, meta in enumerate(shown, 1))
            sections.append(f"{title}\n{listings}")
    quiet = [c for c in cities if not by_city.get(c)]
    if quiet:
        sections.append("📍 " + " · ".join(f"{c}: 0" for c in quiet))
    today = " · ".join(f"{c} {n}" for c, n in sorted(today_by_city.items(),
                                                       key=lambda kv: (-kv[1], order.get(kv[0], len(order)))))
    footer = f"📅 Found today: {sum(today_by_city.values())}" + (f" ({today})" if today else "")
    return "\n\n".join([header, *sections, f"{footer}\n🔎 {criteria}"])


def format_greeting(criteria: str, interval_minutes: int) -> str:
    """Sent each time the service starts, so the user knows alerts are on."""
    return ("👋 Hi! I'm your Property Alert Agent, and I'm up and running.\n\n"
            "I'll message you here as soon as new listings matching your search are added.\n\n"
            f"🔎 Watching for: {criteria}\n"
            f"⏱ Checking every {interval_minutes} min")


class PropertyAlertMonitor:
    """
    source : PineconeListingSource (anything with list_ids() and fetch(ids))
    send   : callable(text) that delivers an alert and raises if it could not
    """

    def __init__(
        self,
        send: Callable[[str], None],
        source: PineconeListingSource | None = None,
        store: AlertStore | None = None,
        alert_filter: AlertFilter | None = None,
        interval_minutes: int | None = None,
        timezone_name: str | None = None,
        top_per_city: int | None = None,
    ) -> None:
        self._send = send
        self._source = source or PineconeListingSource()
        self._store = store or AlertStore(Config.PROPERTY_ALERT_DB_FILE)
        self._filter = alert_filter or AlertFilter.from_config()
        self._interval = 60 * (interval_minutes or Config.PROPERTY_ALERT_INTERVAL_MINUTES)
        self._tz = ZoneInfo(timezone_name or Config.PROPERTY_ALERT_TIMEZONE)
        self._stopped = threading.Event()
        self._greeted = False
        self._top = top_per_city or Config.PROPERTY_ALERT_TOP_PER_CITY

    # ------------------------------------------------------------------

    def _start_of_today_utc(self, now: datetime | None = None) -> str:
        local = (now or datetime.now(timezone.utc)).astimezone(self._tz)
        midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
        return midnight.astimezone(timezone.utc).isoformat(timespec="seconds")

    def check(self) -> int:
        """One check of the index; returns how many matches were alerted."""
        ids = self._source.list_ids()
        if not self._store.is_baselined():
            self._baseline(ids)
        self._recheck_if_filter_changed()

        seen = self._store.seen_ids()
        new_ids = [i for i in ids if i not in seen]
        if new_ids:
            listings = self._source.fetch(new_ids)
            matches = {i: meta for i, meta in listings.items() if self._filter.matches(meta)}
            self._store.record(new_ids, matches)
            logger.info("[property_alerts] %d new listing(s) in the index, %d match", len(new_ids), len(matches))
        return self._deliver()

    def _city_label(self, meta: dict) -> str:
        """The city a match is counted under: a configured city, else its own, else 'Other'."""
        return self._filter.city_of(meta) or str(meta.get("city") or "").strip() or "Other"

    def _recheck_if_filter_changed(self) -> None:
        """When the filter differs from the last check's (e.g. 3 bedrooms → 3 or more), today's
        listings that didn't match are checked again, so the new filter covers today too."""
        current = repr(self._filter)
        if self._store.get_meta("filter") == current:
            return
        # No stored filter (a store from before this check existed) counts as a change too.
        # Only listings indexed today are re-checked: the backlog recorded at the first check
        # also has today's first_seen, and must stay quiet.
        since = self._start_of_today_utc()
        listings = self._source.fetch(self._store.unmatched_seen_since(since))
        today = {i: m for i, m in listings.items() if str(m.get("crawled_at") or "") >= since}
        matches = {i: meta for i, meta in today.items() if self._filter.matches(meta)}
        self._store.record([], matches)
        self._store.set_meta("filter", current)
        logger.info("[property_alerts] filter is now: %s — re-checked %d of today's listings, "
                    "%d match", self._filter.describe(), len(today), len(matches))

    def _baseline(self, ids: list[str]) -> None:
        """First check: listings indexed before today count as seen (no alert for the backlog);
        today's are left as new, so the next step alerts the ones that match."""
        forgotten = self._store.forget_old_baseline()
        seen = self._store.seen_ids()
        candidates = [i for i in ids if i not in seen]
        since = self._start_of_today_utc()
        listings = self._source.fetch(candidates)
        today = {i for i, meta in listings.items() if str(meta.get("crawled_at") or "") >= since}
        self._store.baseline([i for i in candidates if i not in today])
        self._store.set_meta("filter", repr(self._filter))   # today's listings are checked next
        logger.info("[property_alerts] first check%s: %d listings in the index, %d of them indexed "
                    "today — those are checked against the filter, older ones are not alerted",
                    " (redone)" if forgotten else "", len(ids), len(today))

    def report(self) -> str:
        """How today's listings fare against the filter: matched, or why not — a diagnosis."""
        since = self._start_of_today_utc()
        listings = self._source.fetch(self._source.list_ids())
        today = {i: m for i, m in listings.items() if str(m.get("crawled_at") or "") >= since}
        reasons = Counter(self._filter.reject_reason(m) or "matched" for m in today.values())
        lines = [f"Filter: {self._filter.describe()}",
                 f"Listings in the index: {len(listings)}, indexed today: {len(today)}"]
        lines += [f"  {reason:<12} {count}" for reason, count in reasons.most_common()]
        for reason, key in (("type", "type"), ("city", "city"), ("bedrooms", "rooms")):
            values = Counter(str(m.get(key)) for m in today.values()
                             if self._filter.reject_reason(m) == reason)
            if values:
                lines.append(f"Rejected for {reason}, most common {key} values: "
                             + ", ".join(f"{v} ({n})" for v, n in values.most_common(10)))
        return "\n".join(lines)

    def _deliver(self) -> int:
        pending = self._store.pending()
        if not pending:
            return 0
        by_city: dict[str, list[dict]] = {}
        for meta in pending.values():
            by_city.setdefault(self._city_label(meta), []).append(meta)
        today = Counter(self._city_label(m) for m in self._store.found_since(self._start_of_today_utc()))
        text = format_alert(by_city, dict(today), list(self._filter.cities), self._filter.describe(),
                            top=self._top)
        try:
            self._send(text)
        except Exception as exc:
            logger.error("[property_alerts] could not deliver the alert for %d listing(s), "
                         "retrying next check: %s", len(pending), exc)
            return 0
        self._store.mark_alerted(list(pending))
        return len(pending)

    # ------------------------------------------------------------------

    def greet(self) -> bool:
        """Tell the user the service is up; a failed send is logged (and retried by start())."""
        try:
            self._send(format_greeting(self._filter.describe(), self._interval // 60))
        except Exception as exc:
            logger.warning("[property_alerts] could not send the start-up greeting, "
                           "trying again next check: %s", exc)
            return False
        self._greeted = True
        return True

    def start(self) -> None:
        """Greet, check now, then every interval, until stop(). The greeting is retried each
        check until it is delivered (e.g. once someone has messaged the bot)."""
        logger.info("[property_alerts] watching for: %s — every %d min",
                    self._filter.describe(), self._interval // 60)
        self.greet()
        while not self._stopped.is_set():
            if not self._greeted:
                self.greet()
            try:
                self.check()
            except ValueError:
                raise   # configuration error — run_service reports it and exits
            except Exception:
                logger.exception("[property_alerts] check failed; trying again next interval")
            self._stopped.wait(self._interval)

    def stop(self) -> None:
        self._stopped.set()

    def close(self) -> None:
        self._store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
        self.close()
