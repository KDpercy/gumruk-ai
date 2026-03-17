from __future__ import annotations

"""
Search — retrieves relevant chunks from the FAISS index and passes them to
Claude Opus 4.6 to generate a grounded answer with source citations.
"""

import os
import logging
from dataclasses import dataclass

import numpy as np
import anthropic
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=True)
logger = logging.getLogger(__name__)

TOP_K = int(os.getenv("TOP_K", "8"))

SYSTEM_PROMPT = """\
You are an expert assistant specializing in Turkish customs regulations, \
import/export laws, and trade procedures. Your answers are based exclusively \
on the retrieved legal excerpts provided to you.

Rules:
- Answer in the same language the user uses (Turkish or English).
- Always cite your sources with [Source: <title>, <url>] after each key claim.
- If the retrieved context does not contain sufficient information to answer, \
  say so clearly — do not fabricate legal details.
- Be precise and concise; users may act on your answers for compliance purposes.
"""


@dataclass
class SearchResult:
    answer: str
    sources: list
    chunks_used: int


class Searcher:
    def __init__(self) -> None:
        from indexer import get_indexer
        self._indexer = get_indexer()
        self._anthropic = anthropic.Anthropic()
        logger.info("Searcher ready — %d chunks indexed", self._indexer.collection_count())

    def retrieve(self, query: str, top_k: int = TOP_K) -> list:
        if self._indexer.collection_count() == 0:
            return []
        vecs = self._indexer.embed([query])
        k = min(top_k, self._indexer.collection_count())
        distances, indices = self._indexer._index.search(vecs, k)
        chunks = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            meta = self._indexer._metadata[idx]
            chunks.append({**meta, "distance": float(dist)})
        return chunks

    def _build_context(self, chunks: list) -> str:
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                f"[{i}] Title: {chunk['title']}\n"
                f"Source: {chunk['source']} | URL: {chunk['url']}\n"
                f"Language: {chunk['language']}\n\n"
                f"{chunk['text']}\n"
            )
        return "\n---\n".join(parts)

    def search(self, query: str, top_k: int = TOP_K) -> SearchResult:
        if self._indexer.collection_count() == 0:
            return SearchResult(
                answer="The database is empty. Please run: python update.py",
                sources=[],
                chunks_used=0,
            )

        chunks = self.retrieve(query, top_k=top_k)
        if not chunks:
            return SearchResult(
                answer="No relevant documents found for this query.",
                sources=[],
                chunks_used=0,
            )

        context = self._build_context(chunks)
        user_message = (
            f"Retrieved legal context:\n\n{context}\n\n"
            f"---\n\nUser question: {query}"
        )

        with self._anthropic.messages.stream(
            model="claude-opus-4-6",
            max_tokens=2048,
            thinking={"type": "adaptive"},
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        ) as stream:
            final = stream.get_final_message()

        answer_text = ""
        for block in final.content:
            if block.type == "text":
                answer_text += block.text

        seen_urls: set = set()
        sources = []
        for chunk in chunks:
            if chunk["url"] not in seen_urls:
                seen_urls.add(chunk["url"])
                sources.append({
                    "title": chunk["title"],
                    "url": chunk["url"],
                    "source": chunk["source"],
                    "language": chunk["language"],
                })

        return SearchResult(
            answer=answer_text.strip(),
            sources=sources,
            chunks_used=len(chunks),
        )


_searcher = None


def get_searcher() -> Searcher:
    global _searcher
    if _searcher is None:
        _searcher = Searcher()
    return _searcher
