"""Planner node — two-phase, expert-depth decomposition.

Phase 1: brainstorm the must-cover concepts / types / distinctions an expert expects.
Phase 2: build the outline so EVERY must-cover concept is covered — which defeats the
LLM's strong default "generic overview" prior. Tags each section needs_research so the
downstream workers stay lightweight.
"""
from __future__ import annotations

from .. import config as cfg
from ..llm import get_llm, to_text
from ..state import BlogState, Outline

_BRAINSTORM_SYS = """You are a subject-matter expert. For the given topic, list the KEY
concepts, subtopics, TYPES, and important DISTINCTIONS a comprehensive, expert-level
article MUST cover. Be specific and technical; include the main categories/types and
their trade-offs (e.g., for "graph modeling": property graphs vs RDF/triple-stores, the
labeled-property-graph model, schema & relationship-modeling patterns, knowledge graphs).
Return 8-14 concise bullet points. If the topic is ambiguous, choose the most substantive
technical interpretation."""

_SYS = """You are a senior technical writer and developer advocate. Prepare a highly
ACTIONABLE outline for a technical blog post aimed at developers.

You are given the topic, a factual scoping briefing, and a list of MUST-COVER concepts;
every must-cover concept should be handled by some section (no dropped concepts, no filler).

HARD REQUIREMENTS
- Choose {min_s}-{max_s} sections that fit a technical blog.
- Each section needs: a one-sentence `goal` (what the reader can DO/UNDERSTAND after it),
  3-5 concrete, non-overlapping `bullets`, and a per-section `target_words`
  (size sensibly; a typical post is ~1500-2500 words total).
- Bullets must be actionable and TESTABLE — start with verbs like build / compare /
  measure / verify / implement. NEVER "explain X" or "discuss X".
- Include EXACTLY ONE section on "common mistakes / pitfalls and how to avoid them".
- Across the outline, explicitly include at least: a minimal working example or code
  sketch; an edge case / failure mode; performance or cost considerations; security or
  privacy considerations; and debugging / observability (logs, metrics, traces).
- Be technical, not generic — use correct terminology; assume a developer reader.

STRUCTURE (prefer an engineering arc)
  Problem -> Intuition -> Approach -> Implementation -> Trade-offs -> Testing ->
  Observability -> Common Mistakes -> Conclusion (end with a production-readiness
  checklist + next steps). Crisp intro/problem-framing first; core concepts before
  advanced detail.

ALSO PRODUCE
- A Brief: audience (developer), tone, angle/thesis, reader takeaway. If the topic is
  ambiguous, state the chosen technical interpretation in the angle.
- 5-8 SEO keywords.
- Per-section `needs_research`: TRUE for recent/time-sensitive/factual/statistical/niche
  content beyond stable general knowledge; FALSE for evergreen/conceptual content. When
  in doubt prefer TRUE; give a one-line research_reason; if TRUE add 1-3 `research_queries`.

Ground factual claims in the scoping briefing; do not invent facts. Output MUST strictly
match the schema."""


def planner_node(state: BlogState) -> dict:
    topic = state["topic"]
    scoping = state.get("scoping_notes", "")

    # Phase 1: expert brainstorm of must-cover concepts (commits to the taxonomy first).
    brain = get_llm(cfg.PLANNER_MODEL, temperature=0.5, max_tokens=800)
    concepts = to_text(
        brain.invoke(
            [
                ("system", _BRAINSTORM_SYS),
                ("human", f"Topic: {topic}\n\nScoping briefing:\n{scoping}"),
            ]
        )
    )

    # Phase 2: build the outline that must cover every concept.
    llm = get_llm(cfg.PLANNER_MODEL, temperature=0.4, max_tokens=2500)
    outline: Outline = llm.with_structured_output(Outline).invoke(
        [
            ("system", _SYS.format(min_s=cfg.MIN_SECTIONS, max_s=cfg.MAX_SECTIONS)),
            (
                "human",
                f"Topic: {topic}\n\nScoping briefing:\n{scoping}\n\n"
                f"MUST-COVER concepts:\n{concepts}",
            ),
        ]
    )
    return {
        "brief": outline.brief.model_dump(),
        "outline": [s.model_dump() for s in outline.sections],
        "keywords": outline.keywords,
    }
