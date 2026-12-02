"""Which crawled listings are worth an alert: type, bedrooms, price and city."""
import re
import unicodedata
from dataclasses import dataclass

from core.src.config.config import Config

# Words for each alert type, in the languages listing sites use (English, Dutch, French).
# Matched in the listing's type field — some sites store their own word there ("Appartement",
# "Woning", "Maison") rather than the crawler's English label — then its title, then its text.
TYPE_WORDS: dict[str, tuple[str, ...]] = {
    "apartment": ("apartment", "appartment", "appartement", "appartementen", "flat", "duplex",
                  "triplex", "penthouse", "loft", "ground floor", "gelijkvloers", "rez-de-chaussee"),
    "house": ("house", "huis", "woning", "maison", "villa", "bungalow", "townhouse", "town house",
              "rijwoning", "halfopen", "open bebouwing", "bel-etage", "herenhuis", "fermette",
              "hoeve", "cottage", "mansion", "farmhouse", "semi-detached", "detached", "terraced"),
}
TYPE_ALIASES = {"appartment": "apartment", "appartement": "apartment", "flat": "apartment",
                "houses": "house", "apartments": "apartment"}

# Other names a city goes by on listing sites (Dutch, French, German, English), and its
# districts / communes, which sites often give as the "city".
CITY_ALIASES: dict[str, set[str]] = {
    "brussels": {"brussel", "bruxelles", "brussels", "anderlecht", "auderghem", "oudergem",
                 "berchem-sainte-agathe", "sint-agatha-berchem", "etterbeek", "evere", "forest",
                 "vorst", "ganshoren", "ixelles", "elsene", "jette", "koekelberg", "laeken", "laken",
                 "molenbeek-saint-jean", "sint-jans-molenbeek", "molenbeek", "saint-gilles",
                 "sint-gillis", "saint-josse-ten-noode", "sint-joost-ten-node", "schaerbeek",
                 "schaarbeek", "uccle", "ukkel", "watermael-boitsfort", "watermaal-bosvoorde",
                 "woluwe-saint-lambert", "sint-lambrechts-woluwe", "woluwe-saint-pierre",
                 "sint-pieters-woluwe", "neder-over-heembeek", "haren"},
    "antwerp": {"antwerpen", "anvers", "antwerp", "berchem", "borgerhout", "deurne", "ekeren",
                "hoboken", "merksem", "wilrijk", "berendrecht", "zandvliet", "lillo"},
    "ghent": {"gent", "gand", "ghent", "gentbrugge", "ledeberg", "mariakerke", "drongen",
              "wondelgem", "oostakker", "sint-amandsberg", "sint-denijs-westrem", "zwijnaarde",
              "afsnee", "desteldonk", "mendonk", "sint-kruis-winkel", "tronchiennes"},
    "mechelen": {"malines", "mecheln", "mechelen", "walem", "heffen", "leest", "hombeek", "muizen"},
    "zaventem": {"zaventem", "sint-stevens-woluwe", "nossegem", "sterrebeek"},
    "leuven": {"louvain", "leuven", "heverlee", "kessel-lo", "wilsele", "wijgmaal"},
    "bruges": {"brugge", "bruges"},
    "liege": {"luik", "liege"},
}
# Postcodes of each city (and its districts), for listings whose city name doesn't match
CITY_POSTCODES: dict[str, set[str]] = {
    "brussels": {str(p) for p in (1000, 1020, 1030, 1040, 1050, 1060, 1070, 1080, 1081, 1082, 1083,
                                  1090, 1120, 1130, 1140, 1150, 1160, 1170, 1180, 1190, 1200, 1210)},
    "antwerp": {str(p) for p in (2000, 2018, 2020, 2030, 2040, 2050, 2060, 2100, 2140, 2170, 2180,
                                 2600, 2610, 2660)},
    "ghent": {str(p) for p in (9000, 9030, 9031, 9032, 9040, 9041, 9042, 9050, 9051, 9052)},
    "mechelen": {"2800", "2801", "2811", "2812"},
    "zaventem": {"1930", "1932", "1933"},
}

# "3 bedrooms", "3 bed", "3 slaapkamers", "3 slpk", "3 chambres", "3 ch." — when rooms is missing
_BEDROOMS = re.compile(
    r"(?<![\d.,])(\d{1,2})\s*(?:-\s*)?(?:bedrooms?|beds?(?![a-z])|bdrms?|bdr\.?(?![a-z])"
    r"|slaapkamers?|slpk\.?|chambres?|ch\.)",
    re.IGNORECASE,
)


def normalise(text: str) -> str:
    """'  Liège ' → 'liege'; accents and case don't matter when comparing names."""
    decomposed = unicodedata.normalize("NFKD", text)
    return " ".join("".join(c for c in decomposed if not unicodedata.combining(c)).lower().split())


def _csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _first_type(text: str) -> str | None:
    """The alert type whose word comes first in the text ('Apartment in a house' → apartment)."""
    best: tuple[int, str] | None = None
    for kind, words in TYPE_WORDS.items():
        for word in words:
            match = re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])", text)
            if match and (best is None or match.start() < best[0]):
                best = (match.start(), kind)
    return best[1] if best else None


def listing_type(listing: dict) -> str | None:
    """'apartment', 'house' or None. The type field decides when the listing has one (a type
    the alerts don't cover — studio, room, garage — gives None); else the title, else the text."""
    kind = normalise(str(listing.get("type") or ""))
    if kind:
        return _first_type(kind)
    for key in ("title", "text"):
        found = _first_type(normalise(str(listing.get(key) or "")))
        if found:
            return found
    return None


def bedrooms(listing: dict) -> float | None:
    number = _number(listing.get("rooms"))
    if number is not None:
        return number
    for key in ("title", "text"):
        match = _BEDROOMS.search(str(listing.get(key) or ""))
        if match:
            return float(match.group(1))
    return None


@dataclass(frozen=True)
class AlertFilter:
    types: frozenset[str]          # "house" and/or "apartment"
    bedrooms: int | None           # minimum bedroom count; None → any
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
                wanted |= set(TYPE_WORDS)
            elif name in TYPE_WORDS:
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

    def _city_keys(self) -> list[str]:
        """Each configured city as a CITY_ALIASES key when it is one ('Gent' → 'ghent')."""
        keys = []
        for city in self.cities:
            name = normalise(city)
            keys.append(next((k for k, names in CITY_ALIASES.items() if name == k or name in names), name))
        return keys

    def city_of(self, listing: dict) -> str | None:
        """The configured city a listing is in, as configured ('Ghent' for 'Gentbrugge' or
        9050), or None. With no cities configured: the listing's own city."""
        if not self.cities:
            return str(listing.get("city") or "").strip() or None
        city = normalise(str(listing.get("city") or ""))
        postcode = str(listing.get("postcode") or "").strip()
        for configured, key in zip(self.cities, self._city_keys()):
            names = CITY_ALIASES.get(key, set()) | {key}
            # "antwerpen", "antwerpen-berchem", "bruxelles 1000", "gent (sint-amandsberg)"
            if city and any(re.match(rf"{re.escape(n)}(?![a-z])", city) for n in names):
                return configured
            if postcode and postcode in CITY_POSTCODES.get(key, set()):
                return configured
        return None

    def _city_matches(self, listing: dict) -> bool:
        return self.city_of(listing) is not None

    def reject_reason(self, listing: dict) -> str | None:
        """Why a listing is not alerted ('type', 'bedrooms', 'price', 'city', 'availability'),
        or None when it matches. listing: the Pinecone metadata the crawler writes."""
        if listing.get("availability", "available") != "available":
            return "availability"
        if listing_type(listing) not in self.types:
            return "type"
        if self.bedrooms is not None:
            count = bedrooms(listing)
            if count is None or count < self.bedrooms:
                return "bedrooms"
        if self.max_price is not None:
            price = _number(listing.get("price"))
            if price is None or price > self.max_price:
                return "price"
        if self.cities and not self._city_matches(listing):
            return "city"
        return None

    def matches(self, listing: dict) -> bool:
        return self.reject_reason(listing) is None

    def describe(self) -> str:
        types = " or ".join(sorted(self.types))
        parts = [types]
        if self.bedrooms is not None:
            parts.append(f"{self.bedrooms}+ bed")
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
