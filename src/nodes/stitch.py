"""Stitch / Coherence Editor — the reduce step.

Takes the independently-written section drafts (in outline order) and merges them
into ONE coherent post: adds an intro + conclusion, smooths transitions, removes
repetition, and unifies voice/terminology. This is the counterweight that repays
the coherence given up by parallel drafting.
"""
from __future__ import annotations

from .. import config as cfg
from ..llm import get_llm, to_text
from ..state import BlogState

_SYS = """You are the managing editor assembling a single blog post from section
drafts written independently by different writers.

Your job:
- Order the sections as given and weld them into one seamless article by one voice.
- Add a compelling introduction and a strong conclusion if not already present.
- Smooth transitions between sections; remove duplicated explanations; make
  terminology and tone consistent.
- PRESERVE all factual content and inline citation links [text](url) exactly.
- Do NOT add new facts or citations. Do not water down specifics.
- Output clean Markdown with a single top-level `# Title` and `##` section headings."""


def _assemble(state: BlogState) -> str:
    outline = state.get("outline", [])
    drafts = state.get("section_drafts", {})
    ordered = [drafts.get(s["id"], "") for s in outline if drafts.get(s["id"])]
    return "\n\n".join(ordered)


def stitch_node(state: BlogState) -> dict:
    raw = _assemble(state)
    brief = state.get("brief", {})
    llm = get_llm(cfg.WRITER_MODEL, temperature=0.5, max_tokens=6000)
    msg = llm.invoke(
        [
            ("system", _SYS),
            (
                "human",
                f"Topic: {state['topic']}\nBrief: {brief}\n\n"
                f"Section drafts (in order):\n\n{raw}",
            ),
        ]
    )
    return {"draft": to_text(msg)}
