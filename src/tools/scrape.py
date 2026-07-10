"""Deep content extraction (Firecrawl), optional.

Enabled only when USE_SCRAPE=true AND FIRECRAWL_API_KEY is set. Tavily already
returns substantial page content, so scraping is an opt-in enhancement for
sections that need the full text of a specific URL.
"""
from __future__ import annotations

import logging

from .. import config as cfg

logger = logging.getLogger("blog_agent.scrape")

_app = None


def _get_app():
    global _app
    if _app is not None:
        return _app
    if not (cfg.USE_SCRAPE and cfg.FIRECRAWL_API_KEY):
        return None
    try:
        from firecrawl import FirecrawlApp

        _app = FirecrawlApp(api_key=cfg.FIRECRAWL_API_KEY)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Firecrawl init failed: %s", exc)
        _app = None
    return _app


def scrape_url(url: str) -> str:
    """Return markdown for a URL, or '' if scraping is disabled/fails."""
    app = _get_app()
    if app is None:
        return ""
    try:
        result = app.scrape_url(url, params={"formats": ["markdown"]})
        return (result or {}).get("markdown", "") if isinstance(result, dict) else ""
    except Exception as exc:
        logger.warning("Scrape failed for %s: %s", url, exc)
        return ""
