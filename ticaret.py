from __future__ import annotations

"""
Scraper for ticaret.gov.tr — Turkish Ministry of Trade.

Confirmed seed URL (provided by user):
    https://ticaret.gov.tr/gumruk-islemleri

Follows internal links found on that page that stay within ticaret.gov.tr.
Collects both Turkish and English content where available.

NOTE: Do NOT add seed URLs here without confirmation from the project owner.
"""

import time
import logging
from typing import Generator
from dataclasses import dataclass

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

BASE_URL = "https://ticaret.gov.tr"

# Confirmed by user — do not add others without verification
CONFIRMED_SEEDS = [
    "https://ticaret.gov.tr/gumruk-islemleri",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
}


@dataclass
class ScrapedDocument:
    url: str
    title: str
    content: str
    language: str
    source: str


def _get(url: str, session: requests.Session) -> BeautifulSoup | None:
    try:
        resp = session.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "utf-8"
        return BeautifulSoup(resp.text, "lxml")
    except Exception as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        return None


def _extract_text(soup: BeautifulSoup) -> str:
    for tag in soup.select("nav, header, footer, script, style, .menu, #menu, .sidebar, .breadcrumb"):
        tag.decompose()

    for selector in ["article", "main", ".content-area", "#content", ".page-content", ".entry-content", ".icerik"]:
        container = soup.select_one(selector)
        if container:
            return " ".join(container.get_text(separator=" ", strip=True).split())

    return " ".join(soup.get_text(separator=" ", strip=True).split())


def _detect_language(url: str) -> str:
    if "/en/" in url.lower() or url.lower().endswith("/en"):
        return "en"
    return "tr"


RELEVANT_KEYWORDS = (
    "gumruk", "gümrük", "ithalat", "ihracat", "mevzuat",
    "dis-ticaret", "tarife", "teblig", "yonetmelik", "genelge",
    "customs", "import", "export", "legislation", "tariff", "regulation",
)


def _is_relevant_customs_link(href: str) -> bool:
    """Only follow links that stay within ticaret.gov.tr AND are customs/trade related."""
    lower = href.lower()
    is_internal = lower.startswith("/") or lower.startswith(BASE_URL) or lower.startswith("https://www.ticaret.gov.tr")
    if not is_internal:
        return False
    return any(kw in lower for kw in RELEVANT_KEYWORDS)


def scrape_ticaret() -> Generator[ScrapedDocument, None, None]:
    """
    Scrape ticaret.gov.tr starting from the confirmed seed URL.
    Follows internal links one level deep.
    """
    session = requests.Session()
    visited: set[str] = set()

    for seed_url in CONFIRMED_SEEDS:
        if seed_url in visited:
            continue
        visited.add(seed_url)

        logger.info("ticaret.gov.tr: fetching seed %s", seed_url)
        soup = _get(seed_url, session)
        if not soup:
            continue

        title_tag = soup.find("title")
        title = title_tag.get_text(strip=True) if title_tag else seed_url
        text = _extract_text(soup)

        if len(text) > 100:
            yield ScrapedDocument(
                url=seed_url,
                title=title,
                content=text,
                language=_detect_language(seed_url),
                source="ticaret.gov.tr",
            )

        # Follow internal links found on the seed page
        for a in soup.find_all("a", href=True):
            href: str = a["href"].strip()
            if not href or href.startswith("#") or href.startswith("mailto:"):
                continue

            if href.startswith("/"):
                href = BASE_URL + href

            if not _is_relevant_customs_link(href):
                continue
            if href in visited:
                continue

            visited.add(href)
            child_soup = _get(href, session)
            if not child_soup:
                time.sleep(0.5)
                continue

            child_title_tag = child_soup.find("title")
            child_title = child_title_tag.get_text(strip=True) if child_title_tag else href
            child_text = _extract_text(child_soup)

            if len(child_text) > 100:
                yield ScrapedDocument(
                    url=href,
                    title=child_title,
                    content=child_text,
                    language=_detect_language(href),
                    source="ticaret.gov.tr",
                )

            time.sleep(0.5)

        logger.info("ticaret.gov.tr: done — %d pages scraped", len(visited))
