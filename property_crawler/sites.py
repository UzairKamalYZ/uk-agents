"""
The crawler's site list (CRAWLER_SITES_FILE, default sites.json next to this module).

Each site says where its listing pages are and how to read a listing card with CSS
selectors. See README.md for every key.
"""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .filters import Filters

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FieldSelector:
    """
    Where one listing field lives inside a card: the selector's text, or one of its
    attributes; `pattern` (a regex) then keeps its first group, e.g. "(\\d+) bdr".
    """
    selector: str
    attr: str | None = None
    pattern: str | None = None


@dataclass(frozen=True)
class Site:
    name: str
    start_urls: list[str]
    listing_selector: str
    fields: dict[str, FieldSelector] = field(default_factory=dict)
    link_selector: str | None = "a[href]"
    next_page_selector: str | None = None
    max_pages: int = 1
    wait_for: str | None = None        # defaults to listing_selector
    scrolls: int = 0                   # scroll to the bottom this many times (lazy-loaded cards)
    stop_when_seen: bool = True        # stop paging once a page holds nothing new
    city: str | None = None            # used when a card names no city
    currency: str | None = None       # e.g. "EUR"; shown with the price
    property_type: str | None = None   # used when a card names no type
    deal: str | None = None            # "rent" or "sale" when the whole site is one; else detected
    enabled: bool = True
    filters: Filters = field(default_factory=Filters)
    # Filter → the site's own search-URL parameter, e.g. {"min_bedrooms": "minBedroomCount"}:
    # the value is put into every start URL, so the site itself returns only matches.
    filter_params: dict[str, str] = field(default_factory=dict)

    def search_urls(self) -> list[str]:
        """The start URLs with the filter values set as the site's own query parameters."""
        return [_with_params(url, self._query_params()) for url in self.start_urls]

    def _query_params(self) -> dict[str, str]:
        params = {}
        for name, param in self.filter_params.items():
            value = getattr(self.filters, name)
            if value in (None, ()):
                continue
            if isinstance(value, tuple):
                value = ",".join(value)
            elif isinstance(value, float) and value.is_integer():
                value = int(value)
            params[param] = str(value)
        return params


def _with_params(url: str, params: dict[str, str]) -> str:
    if not params:
        return url
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query.update(params)   # the filter wins over a value typed into the URL
    return urlunsplit(parts._replace(query=urlencode(query, safe=",")))


def _field(spec) -> FieldSelector:
    if isinstance(spec, str):
        return FieldSelector(spec)
    return FieldSelector(spec["selector"], spec.get("attr"), spec.get("pattern"))


def _deal(value) -> str | None:
    if value in (None, ""):
        return None
    value = str(value).strip().lower()
    aliases = {"rent": "rent", "rental": "rent", "let": "rent", "sale": "sale", "buy": "sale", "sell": "sale"}
    if value not in aliases:
        raise ValueError(f"deal must be 'rent' or 'sale', not {value!r}")
    return aliases[value]


def _site(raw: dict, default_filters: Filters = Filters()) -> Site:
    start_urls = raw.get("start_urls") or ([raw["url"]] if raw.get("url") else [])
    if not raw.get("name") or not start_urls or not raw.get("listing_selector"):
        raise ValueError("a site needs name, start_urls (or url) and listing_selector")
    filters = default_filters.merged(raw.get("filters"))
    filter_params = dict(raw.get("filter_params") or {})
    unknown = set(filter_params) - set(Filters.__dataclass_fields__)
    if unknown:
        raise ValueError(f"filter_params names unknown filter(s): {', '.join(sorted(unknown))}")
    return Site(
        name=raw["name"],
        start_urls=list(start_urls),
        listing_selector=raw["listing_selector"],
        fields={k: _field(v) for k, v in (raw.get("fields") or {}).items()},
        link_selector=raw.get("link_selector", "a[href]"),
        next_page_selector=raw.get("next_page_selector"),
        max_pages=max(1, int(raw.get("max_pages", 1))),
        wait_for=raw.get("wait_for") or raw["listing_selector"],
        scrolls=int(raw.get("scrolls", 0)),
        stop_when_seen=bool(raw.get("stop_when_seen", True)),
        city=raw.get("city"),
        currency=raw.get("currency"),
        property_type=raw.get("property_type"),
        deal=_deal(raw.get("deal")),
        enabled=bool(raw.get("enabled", True)),
        filters=filters,
        filter_params=filter_params,
    )


def load_sites(path: str | Path) -> list[Site]:
    """The enabled sites in the file, in file order. A malformed site is logged and skipped."""
    path = Path(path)
    if not path.exists():
        logger.warning("[crawler] %s not found — no sites to crawl (set CRAWLER_SITES_FILE)", path)
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        default_filters = Filters.from_dict(data.get("filters"))
    except (TypeError, ValueError) as exc:
        # Crawl nothing rather than index everything unfiltered
        logger.error("[crawler] the \"filters\" block in %s is invalid — no sites crawled: %s", path, exc)
        return []
    sites = []
    for i, raw in enumerate(data.get("sites", [])):
        if isinstance(raw, dict) and not raw.get("enabled", True):
            continue   # switched off: may still lack its selectors
        try:
            site = _site(raw, default_filters)
        except (KeyError, TypeError, ValueError) as exc:
            logger.error("[crawler] site #%d in %s skipped: %s", i + 1, path, exc)
            continue
        sites.append(site)
    return sites
