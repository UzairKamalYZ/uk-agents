"""Reads the crawler's listings from the Pinecone index: every id, and the metadata of given ids."""
import logging
from collections.abc import Iterable

from core.src.config.config import Config

logger = logging.getLogger(__name__)

ID_PREFIX = "crawl-"   # every vector the property crawler writes (property_crawler/extractor.py)
FETCH_BATCH = 100      # ids per fetch call (they travel in the URL)


class PineconeListingSource:
    """index: a pinecone Index (or anything with list(prefix=) and fetch(ids=)); None → from Config."""

    def __init__(self, index=None):
        if index is None and (not Config.PINECONE_API_KEY or not Config.PINECONE_INDEX_NAME):
            raise ValueError("PINECONE_API_KEY and PINECONE_INDEX_NAME must be set")
        self._index = index

    @property
    def index(self):
        if self._index is None:
            from pinecone import Pinecone   # lazy: heavy import
            self._index = Pinecone(api_key=Config.PINECONE_API_KEY).Index(Config.PINECONE_INDEX_NAME)
        return self._index

    def list_ids(self) -> list[str]:
        """Every listing id in the index (the crawler's ids only)."""
        ids: list[str] = []
        for page in self.index.list(prefix=ID_PREFIX):
            # pinecone ≥ 9 yields ListResponse pages (page.vectors[n].id); older SDKs, lists of ids
            items = page.vectors if hasattr(page, "vectors") else page
            ids.extend(item if isinstance(item, str) else item.id for item in items)
        return ids

    def fetch(self, ids: Iterable[str]) -> dict[str, dict]:
        """id → metadata; an id deleted meanwhile is simply missing."""
        ids = list(ids)
        found: dict[str, dict] = {}
        for start in range(0, len(ids), FETCH_BATCH):
            response = self.index.fetch(ids=ids[start : start + FETCH_BATCH])
            vectors = response.vectors if hasattr(response, "vectors") else response["vectors"]
            for vid, vector in vectors.items():
                meta = vector.metadata if hasattr(vector, "metadata") else vector.get("metadata")
                found[vid] = dict(meta or {})
        return found
