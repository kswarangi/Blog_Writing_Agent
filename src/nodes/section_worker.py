"""Section worker — the parallel fan-out unit (one per section).

Each worker: (1) if its section is tagged needs_research, runs the section's
queries and gathers sources; (2) drafts *just that section*, grounding factual
claims in the gathered sources with inline markdown links. Workers run in
parallel via ``Send`` and write disjoint keys into ``research`` / ``section_drafts``.
"""
from __future__ import annotations

from .. import config as cfg
from ..llm import get_llm, to_text
from ..state import WorkerInput
from ..tools.scrape import scrape_url
from ..tools.search import dedupe_sources, web_search

_SYS = """You are a senior technical writer and developer advocate. Write ONE section of a
technical blog post in Markdown.

HARD CONSTRAINTS
- Follow the GOAL and cover ALL bullets IN ORDER — do not skip or merge them.
- Stay close to the target word count (±15%).
- Start with a `## {title}` heading (H2). No H1, no meta-commentary.
- Output ONLY the section content in Markdown.

QUALITY BAR
- Precise and implementation-oriented — a developer should be able to apply it.
- Prefer concrete specifics (APIs, data structures, protocols, exact terms).
- Include at least one of: a small code snippet, a tiny example input, a step checklist,
  or a diagram described in text.
- Briefly note trade-offs (performance / cost / complexity / reliability); call out edge
  cases / failure modes and what to do. If you state a best practice, add the "why".
- Short paragraphs; bullet lists when useful; code fences for code (focused on the bullet).
- No fluff, no marketing language.

GROUNDING
- If research context is provided, ground factual claims in it and cite as [text](url).
  Do NOT fabricate facts, numbers, or citations. If a needed fact is missing, note the
  limitation briefly rather than inventing it.
- Use the shared background only where relevant to THIS section."""


def _gather_research(section: dict) -> list[dict]:
    if not section.get("needs_research"):
        return []
    queries = section.get("research_queries") or [section.get("title", "")]
    sources: list[dict] = []
    for q in queries[: cfg.MAX_QUERIES_PER_SECTION]:
        sources.extend(web_search(q, max_results=cfg.SEARCH_RESULTS))
    sources = dedupe_sources(sources)
    if cfg.USE_SCRAPE:
        for s in sources[:2]:
            md = scrape_url(s.get("url", ""))
            if md:
                s["content"] = md[:4000]
    return sources


def _format_sources(sources: list[dict]) -> str:
    if not sources:
        return ""
    return "\n\n".join(
        f"[{i + 1}] {s['title']} ({s['url']})\n{s['content'][:1200]}"
        for i, s in enumerate(sources)
    )


def section_worker(state: WorkerInput) -> dict:
    section = state["section"]
    brief = state.get("brief", {})
    sources = _gather_research(section)
    research_context = _format_sources(sources)

    context_block = (
        f"Section research context:\n{research_context}"
        if research_context
        else "No external research context for this section (write from general knowledge, no specific unverifiable claims)."
    )

    # Shared grounding: the (small) scoping summary is broadcast to every worker so
    # all sections share one factual baseline. Each worker uses only what's relevant.
    scoping_notes = state.get("scoping_notes", "")
    shared_block = (
        "Shared background (grounding facts common to the whole post — use only what "
        f"is relevant to THIS section, do not force unrelated facts in):\n{scoping_notes}\n\n"
        if scoping_notes
        else ""
    )

    bullets = section.get("bullets") or []
    bullets_str = "\n".join(f"    {i + 1}. {b}" for i, b in enumerate(bullets))

    llm = get_llm(cfg.WRITER_MODEL, temperature=0.7, max_tokens=2400)
    msg = llm.invoke(
        [
            ("system", _SYS.format(title=section.get("title", "Section"))),
            (
                "human",
                f"Overall topic: {state['topic']}\n"
                f"Brief: {brief}\n\n"
                f"{shared_block}"
                f"Section to write:\n"
                f"  title: {section.get('title')}\n"
                f"  goal: {section.get('goal')}\n"
                f"  target words: {section.get('target_words')}\n"
                f"  bullets to cover IN ORDER:\n{bullets_str}\n\n"
                f"{context_block}",
            ),
        ]
    )
    return {
        "section_drafts": {section["id"]: to_text(msg)},
        "research": {section["id"]: sources},
    }
