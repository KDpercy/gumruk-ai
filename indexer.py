from __future__ import annotations

"""
Indexer — chunks scraped documents, generates multilingual embeddings,
and stores them in a FAISS index with a parallel JSON metadata store.

Storage layout (CHROMA_DB_PATH acts as the index directory):
  <index_dir>/index.faiss   — FAISS flat cosine index
  <index_dir>/metadata.json — list of chunk metadata dicts (positional, matches FAISS)
  <index_dir>/id_map.json   — {chunk_id: faiss_position} for deduplication
"""

import os
import json
import hashlib
import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=True)
logger = logging.getLogger(__name__)

INDEX_DIR = os.getenv("CHROMA_DB_PATH", "./chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-mpnet-base-v2")

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
EMBEDDING_DIM = 768  # paraphrase-multilingual-mpnet-base-v2 output dimension


@dataclass
class Document:
    url: str
    title: str
    content: str
    language: str
    source: str


def _chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
    if len(text) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def _chunk_id(url: str, chunk_index: int) -> str:
    return hashlib.sha256(f"{url}::{chunk_index}".encode()).hexdigest()[:32]


class Indexer:
    def __init__(self) -> None:
        os.makedirs(INDEX_DIR, exist_ok=True)
        self._index_path = os.path.join(INDEX_DIR, "index.faiss")
        self._meta_path = os.path.join(INDEX_DIR, "metadata.json")
        self._idmap_path = os.path.join(INDEX_DIR, "id_map.json")

        self._model = SentenceTransformer(EMBEDDING_MODEL)

        # Load or create FAISS index
        if os.path.exists(self._index_path):
            self._index = faiss.read_index(self._index_path)
        else:
            # Inner-product index on L2-normalised vectors = cosine similarity
            self._index = faiss.IndexFlatIP(EMBEDDING_DIM)

        # Load or create metadata and id_map
        self._metadata: list = json.loads(open(self._meta_path).read()) if os.path.exists(self._meta_path) else []
        self._id_map: dict = json.loads(open(self._idmap_path).read()) if os.path.exists(self._idmap_path) else {}

        logger.info("Indexer ready — %d chunks in index", self._index.ntotal)

    def _save(self) -> None:
        faiss.write_index(self._index, self._index_path)
        with open(self._meta_path, "w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False)
        with open(self._idmap_path, "w", encoding="utf-8") as f:
            json.dump(self._id_map, f)

    def embed(self, texts: list) -> np.ndarray:
        vecs = self._model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        # L2-normalise so inner-product == cosine similarity
        faiss.normalize_L2(vecs)
        return vecs

    def index_documents(self, documents: Sequence[Document], batch_size: int = 64) -> int:
        new_texts: list = []
        new_metas: list = []
        new_ids: list = []

        for doc in documents:
            chunks = _chunk_text(doc.content)
            for i, chunk in enumerate(chunks):
                cid = _chunk_id(doc.url, i)
                if cid in self._id_map:
                    continue  # already indexed, skip
                new_ids.append(cid)
                new_texts.append(chunk)
                new_metas.append({
                    "url": doc.url,
                    "title": doc.title,
                    "language": doc.language,
                    "source": doc.source,
                    "text": chunk,
                })

        if not new_ids:
            return 0

        for start in range(0, len(new_ids), batch_size):
            batch_texts = new_texts[start:start + batch_size]
            batch_metas = new_metas[start:start + batch_size]
            batch_ids = new_ids[start:start + batch_size]

            vecs = self.embed(batch_texts)
            for cid, meta in zip(batch_ids, batch_metas):
                self._id_map[cid] = self._index.ntotal + list(batch_ids).index(cid)
            self._metadata.extend(batch_metas)
            self._index.add(vecs)
            logger.info("Indexed %d / %d new chunks", start + len(batch_ids), len(new_ids))

        self._save()
        return len(new_ids)

    def collection_count(self) -> int:
        return self._index.ntotal


_indexer = None


def get_indexer() -> Indexer:
    global _indexer
    if _indexer is None:
        _indexer = Indexer()
    return _indexer
