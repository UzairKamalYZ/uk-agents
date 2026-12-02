"""SQLite record of every listing id already seen, and of the matches still to be alerted."""
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AlertStore:

    def __init__(self, db_file: str | Path):
        Path(db_file).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_file), check_same_thread=False)
        with self._conn:
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS seen (
                       id TEXT PRIMARY KEY,
                       first_seen TEXT NOT NULL
                   )"""
            )
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS matches (
                       id TEXT PRIMARY KEY,
                       found_at TEXT NOT NULL,
                       metadata TEXT NOT NULL,
                       alerted_at TEXT
                   )"""
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS matches_found_at ON matches (found_at)")
            self._conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    def is_baselined(self) -> bool:
        """Whether the listings already in the index have been recorded (the first check)."""
        with self._lock:
            return self._conn.execute(
                "SELECT 1 FROM meta WHERE key = ?", (self._BASELINE_KEY,)).fetchone() is not None

    _BASELINE_KEY = "baseline_v2"

    def forget_old_baseline(self) -> int:
        """The first version's baseline marked every listing in the index as seen, today's too,
        so they were never alerted. Forget those ids (alerted matches stay) so the baseline is
        made again, the new way. Returns how many ids were forgotten."""
        with self._lock, self._conn:
            row = self._conn.execute("SELECT value FROM meta WHERE key = 'baselined'").fetchone()
            if row is None:
                return 0
            forgotten = self._conn.execute(
                "DELETE FROM seen WHERE first_seen = ? AND id NOT IN (SELECT id FROM matches)", (row[0],)
            ).rowcount
            self._conn.execute("DELETE FROM meta WHERE key = 'baselined'")
            return forgotten

    def baseline(self, ids: list[str], when: str | None = None) -> None:
        """First check: these listings (older than today) count as seen, without an alert."""
        when = when or utc_now()
        with self._lock, self._conn:
            self._conn.executemany("INSERT OR IGNORE INTO seen (id, first_seen) VALUES (?, ?)",
                                   [(i, when) for i in ids])
            self._conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                               (self._BASELINE_KEY, when))

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))

    def unmatched_seen_since(self, since_utc: str) -> list[str]:
        """Ids first seen at or after this time that did not match (to re-check under a new filter)."""
        with self._lock:
            return [row[0] for row in self._conn.execute(
                "SELECT id FROM seen WHERE first_seen >= ? AND id NOT IN (SELECT id FROM matches)",
                (since_utc,))]

    def seen_ids(self) -> set[str]:
        with self._lock:
            return {row[0] for row in self._conn.execute("SELECT id FROM seen")}

    def record(self, seen: list[str], matches: dict[str, dict], when: str | None = None) -> None:
        """Mark ids as seen and keep the matching ones (id → metadata) until they are alerted."""
        when = when or utc_now()
        with self._lock, self._conn:
            self._conn.executemany("INSERT OR IGNORE INTO seen (id, first_seen) VALUES (?, ?)",
                                   [(i, when) for i in seen])
            self._conn.executemany(
                "INSERT OR IGNORE INTO matches (id, found_at, metadata) VALUES (?, ?, ?)",
                [(i, when, json.dumps(meta, ensure_ascii=False)) for i, meta in matches.items()],
            )

    def pending(self) -> dict[str, dict]:
        """Matches not alerted yet, oldest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, metadata FROM matches WHERE alerted_at IS NULL ORDER BY found_at, id"
            ).fetchall()
        return {i: json.loads(meta) for i, meta in rows}

    def mark_alerted(self, ids: list[str], when: str | None = None) -> None:
        when = when or utc_now()
        with self._lock, self._conn:
            self._conn.executemany("UPDATE matches SET alerted_at = ? WHERE id = ?", [(when, i) for i in ids])

    def found_since(self, since_utc: str) -> list[dict]:
        """Metadata of the matches found at or after this UTC ISO time (the start of the local day)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT metadata FROM matches WHERE found_at >= ?", (since_utc,)
            ).fetchall()
        return [json.loads(meta) for (meta,) in rows]

    def count_found_since(self, since_utc: str) -> int:
        """Matches found at or after this UTC ISO time (the start of the local day)."""
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM matches WHERE found_at >= ?", (since_utc,)
            ).fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
