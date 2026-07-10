"""Critic — a self-verifying LLM judge (evaluate + verify-on-demand + memory).

All verification now lives INSIDE the Critic (no separate verifier node), in two
internal phases:
  1. Judge the draft against the cached snippet evidence; flag any claim it cannot
     confirm (`sections_needing_verification`).
  2. For each flagged section it hasn't already fetched, scrape that section's source
     page (deep_fetch), add the full text to the evidence, and re-judge once. If a
     claim is unsupported even by the full page, it becomes a normal issue (remove/soften).

MEMORY: fetched pages persist in state["scraped"] (merged across passes), so a
section is never re-scraped and confirmed claims aren't re-litigated. Bounded by a
total scrape budget (MAX_VERIFY_SCRAPES).

The Critic only JUDGES (and gathers evidence to judge well). The Reviser FIXES.
"""
from __future__ import annotations

from .. import config as cfg
from ..evidence import format_evidence
from ..llm import get_llm
from ..state import BlogState, Critique
from ..tools.search import deep_fetch

_SYS = """You are a rigorous editor-in-chief reviewing a blog draft for publication.

You are given the draft and SOURCE EVIDENCE (retrieved snippets, and for some sections
a "VERIFIED FULL PAGE"). Run a FAITHFULNESS check: does each factual claim follow from
the evidence?

SCORING SCALE (anchored — use it literally):
- 6 = notable gaps or unsupported claims; needs real revision.
- 7 = solid, but at least one substantive weakness a reader would notice.
- 8 = PUBLISH-READY: accurate, well-structured, expert-credible. An 8 MAY still come
  with minor polish suggestions — having improvement ideas does NOT cap the score
  below 8. Only substantive problems (wrong/unsupported claims, missing key subtopics,
  structural flaws) justify staying below 8.
- 9 = exceptional; would stand out on a top engineering blog.
Judge the draft in front of you against these anchors — do not reserve 8+ for a
hypothetical perfect draft.

Score 0-10 on the WEIGHTED rubric:
- Factual accuracy (no fabrication) [heaviest]. Apply the right standard per section:
  researched sections must be FAITHFUL to their evidence and cite it; sections written
  from general knowledge (marked "NO sources") are judged on correctness/plausibility —
  do NOT penalize them for lacking citations (that is by design).
- Completeness & DEPTH — would a subject-matter EXPERT consider this comprehensive? Are
  the canonical subtopics, TYPES, and key DISTINCTIONS covered, or is it superficial/generic?  [heavy]
- Structure & coherence (logical flow, intro/conclusion, transitions)
- Tone & readability (matches audience, engaging, not repetitive)
- Formatting (clean markdown, single H1, sensible headings)

Rules:
- Be honest, not reflexively harsh. Set `passes` true when publish-ready (>= {threshold}).
- Minor polish ideas go in `instructions` WITHOUT lowering an otherwise-8 draft below 8.
- The section list marks each section's evidence status. Use it:
    * "[N sources available]" — if a factual claim there cannot be confirmed from the
      CURRENT evidence, you may add the section id to `sections_needing_verification`
      so its full source page is fetched and re-checked. At most {max_scrapes} pages
      are fetched per run, so flag ONLY the sections with the most critical doubts.
    * "[NO sources — cannot be verified]" — NEVER flag these; flagging them does
      nothing. These sections were DELIBERATELY written from the model's general
      knowledge (the planner marked them evergreen) — that is the intended design, not
      a defect. Judge them on correctness, clarity, and plausibility. Raise an issue
      ONLY if a claim there is (a) a SPECIFIC stat/number/date/benchmark that demands a
      source, or (b) implausible or likely wrong. Well-explained conceptual content
      without citations is FINE here and must not lower the score.
    * "[FULL PAGE already fetched]" — do NOT re-flag; judge the claims on that page.
      If a claim is unsupported even by the full page, put it in `issues` as
      unsupported (remove/soften), NOT in sections_needing_verification.
- If a claim is fine but would be stronger with an added fact or citation, say so in
  `instructions`.
- If the piece is superficial or OMITS key subtopics/types an expert would expect,
  LOWER the score and NAME the specific missing subtopics in `issues`, with
  `instructions` to add them (the reviser can expand from reliable general knowledge).
- In `issues`, call out unsupported claims. Write specific, actionable `instructions`
  the reviser can follow. Do not rewrite the post yourself."""


def _section_status(state: BlogState, scraped: dict) -> str:
    """Annotate each section with its evidence status so the judge is never blind to
    which sections CAN be verified (have sources) vs cannot (parametric)."""
    research = state.get("research") or {}
    lines = []
    for s in state.get("outline", []):
        sid = s.get("id")
        n = len(research.get(sid) or [])
        if sid in scraped:
            tag = "FULL PAGE already fetched"
        elif n:
            tag = f"{n} sources available"
        else:
            tag = "NO sources — cannot be verified"
        lines.append(f"- {sid}: {s.get('title')}  [{tag}]")
    return "\n".join(lines)


def _judge(state: BlogState, scraped: dict) -> Critique:
    evidence = format_evidence(state.get("research") or {}, scraped or {})
    sec_list = _section_status(state, scraped or {})
    llm = get_llm(cfg.CRITIC_MODEL, temperature=0.0, max_tokens=1500)
    return llm.with_structured_output(Critique).invoke(
        [
            (
                "system",
                _SYS.format(
                    threshold=cfg.QUALITY_THRESHOLD, max_scrapes=cfg.MAX_VERIFY_SCRAPES
                ),
            ),
            (
                "human",
                f"Topic: {state['topic']}\nBrief: {state.get('brief', {})}\n\n"
                f"Sections (id: title [evidence status]):\n{sec_list}\n\n"
                f"Source evidence (verify the draft against these):\n{evidence}\n\n"
                f"Draft to review:\n\n{state.get('draft', '')}",
            ),
        ]
    )


def critic_node(state: BlogState) -> dict:
    research = state.get("research") or {}
    scraped = dict(state.get("scraped") or {})  # MEMORY: pages fetched in earlier passes

    # Phase 1: judge against snippets (+ any pages already fetched before)
    critique = _judge(state, scraped)

    # Phase 2: escalate — fetch full pages only for flagged sections not yet fetched
    budget = cfg.MAX_VERIFY_SCRAPES - len(scraped)
    newly: dict[str, str] = {}
    for sec_id in critique.sections_needing_verification:
        if budget <= 0:
            break
        if sec_id in scraped or not research.get(sec_id):
            continue  # memory: already fetched, or unknown/non-researched section
        url = research[sec_id][0].get("url", "")
        content = deep_fetch(url)
        if content:
            scraped[sec_id] = content
            newly[sec_id] = content
            budget -= 1

    if newly:
        # Re-judge with the fuller evidence, and persist the fetched pages (memory).
        critique = _judge(state, scraped)

    # BACKSTOP (not the primary defense — the prompt is): if the judge still flagged a
    # section that has no sources to fetch, don't let the flag die silently. Convert it
    # into an explicit issue the Reviser can act on, and drop the dead flag.
    live_flags: list[str] = []
    for sec_id in critique.sections_needing_verification:
        if research.get(sec_id) or sec_id in scraped:
            live_flags.append(sec_id)
        else:
            critique.issues.append(
                f"Section '{sec_id}' contains SPECIFIC claims (stats/dates/numbers) that "
                "cannot be verified (no sources were collected for it) — remove the "
                "specific figures or de-specify them; general conceptual content there "
                "is fine as-is."
            )
    critique.sections_needing_verification = live_flags

    updates: dict = {"critique": critique.model_dump()}
    if newly:
        updates["scraped"] = newly

    # KEEP-BEST: remember the highest-scored draft seen so far. Scores oscillate, so the
    # formatter ships the best draft, not whichever one the loop happened to end on.
    # (>= prefers the newer draft on ties — it has more fixes applied.)
    if critique.score >= state.get("best_score", float("-inf")):
        updates["best_score"] = critique.score
        updates["best_draft"] = state.get("draft", "")

    return updates


def route_after_critic(state: BlogState) -> str:
    """Conditional edge: finish (pass or revision cap) or loop to the Reviser."""
    critique = state.get("critique", {})
    revisions = state.get("revision_count", 0)
    score = float(critique.get("score", 0))
    if score >= cfg.QUALITY_THRESHOLD or revisions >= cfg.MAX_REVISIONS:
        return "formatter"
    return "reviser"
