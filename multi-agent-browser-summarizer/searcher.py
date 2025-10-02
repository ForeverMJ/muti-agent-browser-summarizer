"""
Agent A: Web page fetching and text extraction.

This module provides a simple `Searcher` that downloads HTML pages
and extracts readable text using BeautifulSoup.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, List, Optional

import requests
from bs4 import BeautifulSoup


DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


@dataclass
class PageContent:
    url: str
    title: str
    text: str


class Searcher:
    def __init__(self, timeout_seconds: int = 20) -> None:
        self.timeout_seconds = timeout_seconds

    def fetch(self, url: str) -> Optional[PageContent]:
        try:
            response = requests.get(url, headers=DEFAULT_HEADERS, timeout=self.timeout_seconds)
            response.raise_for_status()
        except Exception as exc:  # noqa: BLE001 - broad to report failures upstream
            logging.warning("Failed to fetch %s: %s", url, exc)
            return None

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove non-content elements
        for tag in soup(["script", "style", "noscript", "template"]):
            tag.decompose()

        title = (soup.title.string.strip() if soup.title and soup.title.string else url)
        text = soup.get_text(" ")
        text = self._clean_whitespace(text)
        if not text:
            logging.info("No extractable text from %s", url)
            return None

        return PageContent(url=url, title=title, text=text)

    def fetch_many(self, urls: Iterable[str]) -> List[PageContent]:
        results: List[PageContent] = []
        for url in urls:
            content = self.fetch(url)
            if content:
                results.append(content)
        return results

    @staticmethod
    def _clean_whitespace(text: str) -> str:
        # Normalize whitespace and drop overly long runs
        collapsed = " ".join(part.strip() for part in text.split())
        return collapsed.strip()


__all__ = ["Searcher", "PageContent"]

