"""Shared helper: format cached research snippets (+ any verified full pages) into
an evidence block.

Reused by BOTH the Critic (faithfulness check) and the Reviser (verify / cite /
remove), so the fixer sees exactly the same sources as the judge. Cached snippets
come from search; "verified full pages" are added by the escalating Verifier only
for sections where the snippet was insufficient — no blanket re-crawling.
"""
from __future__ import annotations

from . import config as cfg


def format_evidence(research: dict, scraped: dict | None = None) -> str:
    blocks = []
    research = research or {}
    for sec_id, sources in research.items():
        for s in (sources or [])[: cfg.CRITIC_SOURCES_PER_SECTION]:
            content = (s.get("content") or "")[: cfg.CRITIC_SNIPPET_CHARS]
            blocks.append(
                f"[section: {sec_id}] {s.get('title', '')} ({s.get('url', '')})\n{content}"
            )
    if scraped:
        for sec_id, content in scraped.items():
            if content:
                blocks.append(
                    f"[VERIFIED FULL PAGE - section: {sec_id}]\n"
                    f"{content[: cfg.CRITIC_SCRAPED_CHARS]}"
                )
    if not blocks:
        return "No source evidence was collected (sections written from general knowledge)."
    return "\n\n".join(blocks)
