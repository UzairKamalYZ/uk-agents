"""
Clean the index up. Two jobs, both dry runs unless --yes is given:

    python -m property_crawler.purge                  # vectors the crawler did not write
    python -m property_crawler.purge --yes
    python -m property_crawler.purge --filters        # stored listings that don't match the
    python -m property_crawler.purge --filters --yes  #   filters in sites.json (vector + row)

Run from the repository root.
"""
import argparse
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from .extractor import ID_PREFIX
from .filters import Filters

logger = logging.getLogger(__name__)


def foreign_ids(vector_index) -> list[str]:
    """Ids in the index that the crawler did not write."""
    return [i for page in vector_index.list_ids() for i in page if not i.startswith(ID_PREFIX)]


def purge(vector_index, delete: bool) -> int:
    ids = foreign_ids(vector_index)
    if delete and ids:
        vector_index.delete(ids)
    return len(ids)


def not_matching(store, sites, default_filters: Filters) -> list[tuple[dict, str]]:
    """Stored listings (row, reason) that their site's filters reject now. A site that is no
    longer in sites.json (or switched off) is judged by the shared filters."""
    by_site = {site.name: site.filters for site in sites}
    rejected = []
    for row in store.stored_listings():
        filters = by_site.get(row["site"], default_filters)
        reason = filters.reject_reason(SimpleNamespace(**row))
        if reason:
            rejected.append((row, reason))
    return rejected


def purge_filtered(store, vector_index, sites, default_filters: Filters, delete: bool) -> int:
    rejected = not_matching(store, sites, default_filters)
    if delete and rejected:
        ids = [row["id"] for row, _ in rejected]
        vector_index.delete(ids)          # first the vectors: a failure leaves the rows to retry
        store.delete_listings(ids)
    return len(rejected)


def _shared_filters(sites_file: Path) -> Filters:
    return Filters.from_dict(json.loads(Path(sites_file).read_text(encoding="utf-8")).get("filters"))


def main(argv: list[str] | None = None) -> None:
    from .runtime import setup_logging
    from .seen_store import SeenStore
    from .settings import Settings
    from .sites import load_sites
    from .vector_index import VectorIndex

    setup_logging()
    parser = argparse.ArgumentParser(description="Delete vectors that don't belong in the index.")
    parser.add_argument("--filters", action="store_true",
                        help="delete stored listings that don't match the filters in sites.json")
    parser.add_argument("--yes", action="store_true", help="really delete (default: dry run)")
    args = parser.parse_args(argv)
    s = Settings.from_env()
    vector_index = VectorIndex(s.pinecone_api_key, s.pinecone_index_name, s.embedding_model)
    if args.filters:
        with SeenStore(s.db_file) as store:
            count = purge_filtered(store, vector_index, load_sites(s.sites_file),
                                   _shared_filters(s.sites_file), delete=args.yes)
        what = "stored listing(s) that don't match the filters"
    else:
        count = purge(vector_index, delete=args.yes)
        what = "vector(s) the crawler did not write"
    if args.yes:
        logger.info("[crawler purge] deleted %d %s", count, what)
    else:
        logger.info("[crawler purge] dry run: %d %s would be deleted — run with --yes to delete", count, what)


if __name__ == "__main__":
    main()
