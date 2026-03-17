from __future__ import annotations

"""
update.py — weekly database update script.

Run manually:
    python update.py

Schedule via cron (every Monday at 02:00):
    0 2 * * 1 /path/to/venv/bin/python /path/to/update.py >> /var/log/gumruk_ai_update.log 2>&1
"""

import logging
import time
from datetime import datetime

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("update")

from indexer import Document, get_indexer
from scraper import scrape_resmigazete, scrape_ticaret


def run_update() -> None:
    start = time.time()
    logger.info("=== Gumruk AI — weekly update started at %s ===", datetime.now().isoformat())

    indexer = get_indexer()
    total_docs = 0
    total_chunks = 0

    scrapers = [
        ("resmigazete.gov.tr", scrape_resmigazete),
        ("ticaret.gov.tr", scrape_ticaret),
    ]

    for site_name, scraper_fn in scrapers:
        logger.info("--- Scraping %s ---", site_name)
        docs_batch: list[Document] = []
        site_docs = 0

        try:
            for scraped in scraper_fn():
                docs_batch.append(
                    Document(
                        url=scraped.url,
                        title=scraped.title,
                        content=scraped.content,
                        language=scraped.language,
                        source=scraped.source,
                    )
                )
                site_docs += 1

                # Index in batches of 20 to keep memory low
                if len(docs_batch) >= 20:
                    chunks = indexer.index_documents(docs_batch)
                    total_chunks += chunks
                    docs_batch.clear()
                    logger.info("%s: indexed %d docs (%d chunks total)", site_name, site_docs, total_chunks)

        except Exception as exc:
            logger.error("Scraper %s failed: %s", site_name, exc, exc_info=True)

        if docs_batch:
            chunks = indexer.index_documents(docs_batch)
            total_chunks += chunks

        total_docs += site_docs
        logger.info("%s: finished — %d documents scraped", site_name, site_docs)

    elapsed = time.time() - start
    logger.info(
        "=== Update complete — %d docs, %d chunks indexed, collection size: %d, elapsed: %.1fs ===",
        total_docs,
        total_chunks,
        indexer.collection_count(),
        elapsed,
    )


if __name__ == "__main__":
    run_update()
