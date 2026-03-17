from __future__ import annotations

"""
FastAPI application — Gumruk AI

Endpoints:
  POST /search   — query the RAG system
  POST /update   — trigger a manual database update (background)
  GET  /status   — collection statistics
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("api")

from search import get_searcher
from indexer import get_indexer

PORT = int(os.getenv("PORT", "8000"))
TOP_K = int(os.getenv("TOP_K", "8"))

_update_running = False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    logger.info("Loading embedding model and connecting to ChromaDB...")
    get_searcher()
    logger.info("Ready.")
    yield


app = FastAPI(
    title="Gumruk AI",
    description="RAG-based search over Turkish customs laws and trade regulations.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response models ─────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000, description="Question in Turkish or English")
    top_k: int = Field(default=TOP_K, ge=1, le=20, description="Number of chunks to retrieve")


class SourceItem(BaseModel):
    title: str
    url: str
    source: str
    language: str


class SearchResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    chunks_used: int


class StatusResponse(BaseModel):
    total_chunks: int
    status: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    """
    Query the Turkish customs knowledge base.
    Returns a Claude-generated answer with source citations.
    """
    try:
        result = get_searcher().search(request.query, top_k=request.top_k)
    except Exception as exc:
        logger.error("Search failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

    return SearchResponse(
        answer=result.answer,
        sources=[SourceItem(**s) for s in result.sources],
        chunks_used=result.chunks_used,
    )


def _run_update_background() -> None:
    global _update_running
    if _update_running:
        logger.warning("Update already in progress — skipping")
        return
    _update_running = True
    try:
        from update import run_update
        run_update()
    except Exception as exc:
        logger.error("Background update failed: %s", exc, exc_info=True)
    finally:
        _update_running = False


@app.post("/update", summary="Trigger manual database update")
def trigger_update(background_tasks: BackgroundTasks) -> JSONResponse:
    """
    Kick off a full scrape + re-index in the background.
    Returns immediately; poll /status to track progress.
    """
    if _update_running:
        return JSONResponse(
            status_code=409,
            content={"message": "An update is already running. Please wait."},
        )
    background_tasks.add_task(_run_update_background)
    return JSONResponse(content={"message": "Update started in background."})


@app.get("/status", response_model=StatusResponse)
def status() -> StatusResponse:
    """Return current indexed chunk count and update state."""
    count = get_indexer().collection_count()
    return StatusResponse(
        total_chunks=count,
        status="update_running" if _update_running else "idle",
    )


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=PORT, reload=False)
