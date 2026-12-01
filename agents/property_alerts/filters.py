"""Which crawled listings are worth an alert: type, bedrooms, price and city."""
import unicodedata
from dataclasses import dataclass

from core.src.config.config import Config

# The crawler's property_type labels (property_crawler/classify.py) in each alert type
TYPE_LABELS: dict[str, set[str]] = {
    "house": {"house", "villa", "bungalow"},
    "apartment": {"apartment"},
}
TYPE_ALIASES = {"appartment": "apartment", "appartement": "apartment", "flat": "apartment",
                "houses": "house", "apartments": "apartment"}

# Other spellings of a city as listing sites write it (Dutch, French, German, English).
# Brussels also covers the 19 communes of the Brussels-Capital Region.
CITY_ALIASES: dict[str, set[str]] = {
    "brussels": {"brussel", "bruxelles", "brussels", "brussel stad", "bruxelles ville",
                 "anderlecht", "auderghem", "oudergem", "berchem-sainte-agathe", "sint-agatha-berchem",
                 "etterbeek", "evere", "forest", "vorst", "ganshoren", "ixelles", "elsene", "jette",
                 "koekelberg", "laeken", "laken", "molenbeek-saint-jean", "sint-jans-molenbeek",
                 "molenbeek", "saint-gilles", "sint-gillis", "saint-josse-ten-noode",
                 "sint-joost-ten-node", "schaerbeek", "schaarbeek", "uccle", "ukkel",
                 "watermael-boitsfort", "watermaal-bosvoorde", "woluwe-saint-lambert",
                 "sint-lambrechts-woluwe", "woluwe-saint-pierre", "sint-pieters-woluwe",
                 "neder-over-heembeek", "haren"},
    "antwerp": {"antwerpen", "anvers", "antwerp"},
    "ghent": {"gent", "gand", "ghent"},
    "mechelen": {"malines", "mecheln", "mechelen"},
    "zaventem": {"zaventem", "sint-stevens-woluwe", "nossegem", "sterrebeek"},
    "leuven": {"louvain", "leuven"},
    "bruges": {"brugge", "bruges"},
    "liege": {"luik", "liege"},
}


def normalise(text: str) -> str:
    """'  Liège ' → 'liege'; accents and case don't matter when comparing names."""
    decomposed = unicodedata.normalize("NFKD", text)
    return " ".join("".join(c for c in decomposed if not unicodedata.combining(c)).lower().split())


def _csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


@dataclass(frozen=True)
class AlertFilter:
    types: frozenset[str]          # "house" and/or "apartment"
    bedrooms: int | None           # exact bedroom count; None → any
    max_price: float | None        # inclusive; None → any
    cities: tuple[str, ...]        # as configured, e.g. ("Brussels", "Ghent"); empty → any

    @classmethod
    def from_config(cls) -> "AlertFilter":
        return cls.parse(Config.PROPERTY_ALERT_TYPES, Config.PROPERTY_ALERT_BEDROOMS,
                         Config.PROPERTY_ALERT_MAX_PRICE, Config.PROPERTY_ALERT_CITIES)

    @classmethod
    def parse(cls, types: str, bedrooms: str, max_price: str, cities: str) -> "AlertFilter":
        wanted = set()
        for name in _csv(types.lower()):
            name = TYPE_ALIASES.get(name, name)
            if name in ("both", "all", "any"):
                wanted |= set(TYPE_LABELS)
            elif name in TYPE_LABELS:
                wanted.add(name)
            else:
                raise ValueError(f"PROPERTY_ALERT_TYPES: unknown type {name!r} (house, apartment or both)")
        if not wanted:
            raise ValueError("PROPERTY_ALERT_TYPES must name house, apartment or both")
        return cls(
            types=frozenset(wanted),
            bedrooms=int(bedrooms) if bedrooms.strip() else None,
            max_price=float(max_price) if max_price.strip() else None,
            cities=tuple(_csv(cities)),
        )

    def _city_names(self) -> set[str]:
        names = set()
        for city in self.cities:
            key = normalise(city)
            names |= CITY_ALIASES.get(key, set()) | {key}
            for aliases in CITY_ALIASES.values():   # "Gent" configured → Ghent's aliases too
                if key in aliases:
                    names |= aliases
        return names

    def matches(self, listing: dict) -> bool:
        """listing: the Pinecone metadata the crawler writes (type, rooms, price, city, deal…)."""
        if listing.get("availability", "available") != "available":
            return False
        labels = set().union(*(TYPE_LABELS[t] for t in self.types))
        if normalise(str(listing.get("type") or "")) not in labels:
            return False
        if self.bedrooms is not None and _number(listing.get("rooms")) != self.bedrooms:
            return False
        if self.max_price is not None:
            price = _number(listing.get("price"))
            if price is None or price > self.max_price:
                return False
        if self.cities:
            city = normalise(str(listing.get("city") or ""))
            if not city or city not in self._city_names():
                return False
        return True

    def describe(self) -> str:
        types = " or ".join(sorted(self.types))
        parts = [types]
        if self.bedrooms is not None:
            parts.append(f"{self.bedrooms} bed")
        if self.max_price is not None:
            parts.append(f"≤ {self.max_price:g}")
        if self.cities:
            parts.append(", ".join(self.cities))
        return " · ".join(parts)


def _number(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
