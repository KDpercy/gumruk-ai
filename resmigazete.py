from __future__ import annotations

"""
Scraper for resmigazete.gov.tr — Turkish Official Gazette.

Confirmed base URL (provided by user):
    https://www.resmigazete.gov.tr

Strategy:
  1. Fetch the homepage and discover the search form action URL dynamically.
  2. Submit searches for customs/trade keywords.
  3. Fetch matching gazette entries (HTML pages and PDFs).

All URLs are discovered at runtime from the live site — none are hardcoded
beyond the confirmed base URL above.

NOTE: Do NOT add seed/search URLs here without confirmation from the project owner.
"""

import io
import time
import logging
from typing import Generator
from dataclasses import dataclass
from urllib.parse import urljoin, urlencode

import requests
import pdfplumber
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

BASE_URL = "https://www.resmigazete.gov.tr"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "tr-TR,tr;q=0.9",
}

# Turkish customs / trade keywords to search for
SEARCH_KEYWORDS = [
    "gümrük kanunu",
    "gümrük yönetmeliği",
    "gümrük tebliğ",
    "ithalat rejimi",
    "ihracat rejimi",
    "gümrük tarife",
    "gümrük genelge",
    "ticaret bakanlığı gümrük",
]


@dataclass
class ScrapedDocument:
    url: str
    title: str
    content: str
    language: str
    source: str


def _get(url: str, session: requests.Session) -> requests.Response | None:
    try:
        resp = session.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        return resp
    except Exception as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        return None


def _discover_search_url(session: requests.Session) -> tuple[str, str] | None:
    """
    Fetch the gazette homepage and locate the search form.
    Returns (form_action_url, query_param_name) or None if not found.
    """
    resp = _get(BASE_URL, session)
    if not resp:
        return None

    soup = BeautifulSoup(resp.text, "lxml")

    # Look for a <form> that likely handles search
    for form in soup.find_all("form"):
        action = form.get("action", "")
        # Find the text input field name (query parameter)
        text_input = form.find("input", {"type": ["text", "search"]})
        if text_input and text_input.get("name"):
            action_url = urljoin(BASE_URL, action) if action else BASE_URL
            return action_url, text_input["name"]

    logger.warning(
        "resmigazete.gov.tr: could not discover search form on homepage. "
        "Please provide the search URL manually."
    )
    return None


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            pages_text = []
            for page in pdf.pages[:30]:
                page_text = page.extract_text()
                if page_text:
                    pages_text.append(page_text)
            return " ".join(" ".join(pages_text).split())
    except Exception as exc:
        logger.warning("PDF extraction failed: %s", exc)
        return ""


def _extract_html_text(soup: BeautifulSoup) -> str:
    for tag in soup.select("nav, header, footer, script, style"):
        tag.decompose()
    for selector in ["article", "main", ".icerik", "#icerik", ".content", ".resmi-yazi"]:
        container = soup.select_one(selector)
        if container:
            return " ".join(container.get_text(separator=" ", strip=True).split())
    return " ".join(soup.get_text(separator=" ", strip=True).split())


def _is_gazette_entry(url: str) -> bool:
    """
    Heuristic: gazette article/archive URLs typically contain year-based
    path segments (e.g. /eskiler/2024/...) or /ilanlar/. Only follow these.
    """
    lower = url.lower()
    return any(seg in lower for seg in ["/eskiler/", "/ilanlar/", "/arsiv/", "sayfa="])


def scrape_resmigazete() -> Generator[ScrapedDocument, None, None]:
    """
    Search resmigazete.gov.tr for customs-related gazette entries
    and yield their text content.
    """
    session = requests.Session()
    visited: set[str] = set()

    # Discover search form from the live homepage
    search_info = _discover_search_url(session)
    if not search_info:
        logger.error(
            "resmigazete.gov.tr: search form not found. "
            "Please inspect the site and provide the search URL."
        )
        return

    search_url, query_param = search_info
    logger.info("resmigazete.gov.tr: search endpoint discovered: %s (param: %s)", search_url, query_param)

    for keyword in SEARCH_KEYWORDS:
        logger.info("resmigazete.gov.tr: searching '%s'", keyword)

        params = {query_param: keyword}
        full_search_url = f"{search_url}?{urlencode(params)}"

        resp = _get(full_search_url, session)
        if not resp:
            time.sleep(1.0)
            continue

        soup = BeautifulSoup(resp.text, "lxml")

        # Collect result links from the search page
        result_links = []
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if not href or href.startswith("#"):
                continue
            full_url = urljoin(BASE_URL, href)
            if not full_url.startswith(BASE_URL):
                continue
            if not _is_gazette_entry(full_url):
                continue
            if full_url in visited:
                continue
            title = a.get_text(strip=True) or full_url
            result_links.append({"url": full_url, "title": title})

        logger.info("resmigazete.gov.tr: found %d results for '%s'", len(result_links), keyword)

        for link in result_links:
            url = link["url"]
            visited.add(url)

            entry_resp = _get(url, session)
            if not entry_resp:
                time.sleep(0.5)
                continue

            content_type = entry_resp.headers.get("Content-Type", "")

            if "pdf" in content_type.lower() or url.lower().endswith(".pdf"):
                text = _extract_pdf_text(entry_resp.content)
            else:
                entry_soup = BeautifulSoup(entry_resp.text, "lxml")
                text = _extract_html_text(entry_soup)

            if len(text) > 100:
                yield ScrapedDocument(
                    url=url,
                    title=link["title"],
                    content=text,
                    language="tr",
                    source="resmigazete.gov.tr",
                )

            time.sleep(0.8)

        time.sleep(1.5)

    logger.info("resmigazete.gov.tr: finished — %d entries scraped", len(visited))
