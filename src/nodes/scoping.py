"""Scoping node — 'research-then-plan'.

Runs 1-2 cheap orienting searches on the raw topic and summarizes the current
landscape, so the Planner builds the outline on *today's* facts instead of stale
parametric memory. This single light search also merges the old router: it both
grounds the plan and surfaces whether deeper per-section research is warranted.
"""
from __future__ import annotations

from .. import config as cfg
from ..llm import get_llm, to_text
from ..state import BlogState
from ..tools.search import dedupe_sources, web_search

_SUMMARY_SYS = """You are a technical research analyst preparing a briefing a blog PLANNER
will use to build a deep, accurate technical outline.

From the search results, extract the material most useful for an expert technical article:
- Core definitions and the precise terminology / taxonomy of the topic.
- The main TYPES / approaches / categories and their key DISTINCTIONS and trade-offs.
- Concrete facts, current data/numbers, versions, dates (with the source).
- Common use cases and known pitfalls, if present.
- Anything recent (past a model's training cutoff) a writer would otherwise get wrong.

Write 8-15 tight, specific, factual bullets — concrete over general. Note whether the
topic is time-sensitive or evergreen. Include only what the results support; invent nothing."""


def scoping_node(state: BlogState) -> dict:
    topic = state["topic"]
    year = cfg_year()
    # Diverse angles so the briefing covers definition, taxonomy, practice, and recency.
    queries = [
        topic,
        f"{topic} types approaches trade-offs",
        f"{topic} best practices common mistakes",
        f"{topic} latest {year}",
    ]
    sources: list[dict] = []
    for q in queries:
        sources.extend(web_search(q, max_results=cfg.SCOPING_RESULTS))
    sources = dedupe_sources(sources)

    if not sources:
        notes = (
            "No external search results available (no search key or no hits). "
            "Plan from model knowledge and flag recent/factual sections as gaps."
        )
        return {"scoping_notes": notes, "scoping_sources": []}

    joined = "\n\n".join(
        f"- {s['title']} ({s['url']})\n{s['content'][:800]}" for s in sources
    )
    llm = get_llm(cfg.FAST_MODEL, temperature=0.2, max_tokens=1600)
    msg = llm.invoke(
        [
            ("system", _SUMMARY_SYS),
            ("human", f"Topic: {topic}\n\nSearch results:\n{joined}"),
        ]
    )
    return {"scoping_notes": to_text(msg), "scoping_sources": sources}


def cfg_year() -> str:
    from datetime import date

    return str(date.today().year)
