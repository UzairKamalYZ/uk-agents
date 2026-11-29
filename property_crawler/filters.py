"""
Which listings get indexed. Set in sites.json: a top-level "filters" block applies to
every site, and a site's own "filters" override it key by key, e.g.

    "filters": {"min_bedrooms": 3}

A listing that doesn't match is neither indexed nor stored in the listings table (its
vector and row are deleted if they exist from before).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING

if TYPE_CHECKING:   # extractor imports sites, which imports this module
    from .extractor import Listing

_NUMERIC = {
    "min_bedrooms": ("rooms", "bedrooms", lambda v, lim: v >= lim),
    "max_bedrooms": ("rooms", "bedrooms", lambda v, lim: v <= lim),
    "min_price": ("price", "price", lambda v, lim: v >= lim),
    "max_price": ("price", "price", lambda v, lim: v <= lim),
    "min_area": ("area", "area", lambda v, lim: v >= lim),
    "max_area": ("area", "area", lambda v, lim: v <= lim),
}


@dataclass(frozen=True)
class Filters:
    min_bedrooms: float | None = None
    max_bedrooms: float | None = None
    min_price: float | None = None
    max_price: float | None = None
    min_area: float | None = None      # m²
    max_area: float | None = None
    cities: tuple[str, ...] = ()           # the listing's city contains one of these (any case)
    property_types: tuple[str, ...] = ()   # the listing's type contains one of these (any case)
    keep_unknown: bool = False             # keep a listing whose filtered value couldn't be read

    @classmethod
    def from_dict(cls, raw: dict | None) -> "Filters":
        raw = dict(raw or {})
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown filter(s): {', '.join(sorted(unknown))} "
                             f"(known: {', '.join(sorted(known))})")
        values = {}
        for key, value in raw.items():
            if value is None:
                continue
            if key in _NUMERIC:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"filter {key} must be a number, not {value!r}")
                values[key] = float(value)
            elif key in ("cities", "property_types"):
                if isinstance(value, str):
                    value = [value]
                values[key] = tuple(str(v) for v in value)
            else:
                values[key] = bool(value)
        return cls(**values)

    def merged(self, override: dict | None) -> "Filters":
        """These filters with a site's own "filters" block on top (key by key)."""
        mine = {k: v for k, v in asdict(self).items() if v not in (None, ())}
        mine["keep_unknown"] = self.keep_unknown
        return Filters.from_dict({**mine, **(override or {})})

    def reject_reason(self, listing: Listing) -> str | None:
        """Why the listing doesn't match, or None when it does."""
        for key, (attr, label, ok) in _NUMERIC.items():
            limit = getattr(self, key)
            if limit is None:
                continue
            value = getattr(listing, attr)
            if value is None:
                if not self.keep_unknown:
                    return f"{label} unknown"
            elif not ok(value, limit):
                return f"{label} {_fmt(value)} outside {key.replace('_', ' ')} {_fmt(limit)}"
        for key, attr in (("cities", "city"), ("property_types", "property_type")):
            wanted = getattr(self, key)
            if not wanted:
                continue
            value = (getattr(listing, attr) or "").lower()
            if not value:
                if not self.keep_unknown:
                    return f"{attr.replace('_', ' ')} unknown"
            elif not any(w.lower() in value for w in wanted):
                return f"{attr.replace('_', ' ')} {getattr(listing, attr)!r} not in {key}"
        return None

    def fingerprint(self) -> str:
        """Changes whenever the filters change, so listings seen before are re-checked."""
        if self == Filters():
            return ""
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]

    def describe(self) -> str:
        parts = [f"{k}={_fmt(v) if isinstance(v, float) else v}" for k, v in asdict(self).items()
                 if v not in (None, (), False)]
        return ", ".join(parts) or "none"


def _fmt(n: float) -> str:
    return str(int(n)) if float(n).is_integer() else str(n)
