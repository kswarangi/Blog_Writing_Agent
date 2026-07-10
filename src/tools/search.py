"""Web search tool (Tavily) with graceful degradation.

If no TAVILY_API_KEY is set, ``web_search`` returns an empty list and logs a
warning rather than crashing — the graph then relies on parametric knowledge and
marks research gaps. This is the backstop discussed in the architecture.
"""
from __future__ import annotations

import logging

from .. import config as cfg

logger = logging.getLogger("blog_agent.search")

_client = None


def _get_client():
    global _client
    if _client is not None:
        return _client
    if not cfg.TAVILY_API_KEY:
        return None
    try:
        from tavily import TavilyClient

        _client = TavilyClient(api_key=cfg.TAVILY_API_KEY)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Tavily init failed: %s", exc)
        _client = None
    return _client


def web_search(query: str, max_results: int | None = None) -> list[dict]:
    """Return a list of {title, url, content} dicts. Empty on failure/no key."""
    max_results = max_results or cfg.SEARCH_RESULTS
    client = _get_client()
    if client is None:
        logger.warning("No search available (missing TAVILY_API_KEY) for: %s", query)
        return []
    try:
        resp = client.search(query, max_results=max_results, search_depth="advanced")
    except Exception as exc:
        logger.warning("Search failed for %r: %s", query, exc)
        return []
    return [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "content": r.get("content", ""),
        }
        for r in resp.get("results", [])
    ]


def deep_fetch(url: str) -> str:
    """Fetch the fuller page text for a single URL (used by the escalating verifier).

    Prefers Tavily's extract endpoint (reuses the search key); falls back to
    Firecrawl scrape if configured. Returns '' on any failure — never raises.
    """
    if not url:
        return ""
    client = _get_client()
    if client is not None and hasattr(client, "extract"):
        try:
            resp = client.extract(urls=[url])
            results = resp.get("results") or []
            if results:
                return results[0].get("raw_content") or results[0].get("content") or ""
        except Exception as exc:
            logger.warning("Tavily extract failed for %s: %s", url, exc)
    # Fallback: Firecrawl (only active if USE_SCRAPE + key are set)
    try:
        from .scrape import scrape_url

        return scrape_url(url)
    except Exception:
        return ""


def dedupe_sources(sources: list[dict]) -> list[dict]:
    seen, out = set(), []
    for s in sources:
        url = s.get("url", "")
        if url and url in seen:
            continue
        seen.add(url)
        out.append(s)
    return out
