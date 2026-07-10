"""Reviser — the optimizer half of the reflection loop.

Applies the Critic's instructions to the WHOLE assembled draft (holistic, so voice
stays consistent), increments the revision counter, and hands back to the Critic.
The loop repeats until the score clears the threshold or the revision cap is hit.
"""
from __future__ import annotations

from .. import config as cfg
from ..evidence import format_evidence
from ..llm import get_llm
from ..state import BlogState, Revision

_SYS = """You are a senior editor revising a blog draft based on reviewer feedback.
You are given the SOURCE EVIDENCE (retrieved snippets and any full pages), so you can
actually act on citation feedback instead of guessing — use it.

ACCOUNTABILITY (mandatory): you must return an `instruction_log` with one entry PER
reviewer instruction stating exactly what you did about it. If you cannot fully apply
an instruction, log why and apply the closest compliant action — never silently skip.

REMOVALS ARE NON-NEGOTIABLE: if an instruction or issue says a claim is unsupported /
should be removed / softened / qualified, that claim must NOT appear as an unqualified
factual assertion in your output. Delete it or rewrite it as clearly non-committal
("reports suggest…", "estimates vary…") WITHOUT the specific unverified number/fact.
Deleting content to satisfy the reviewer is SUCCESS, not failure. Do not "fix" an
unsupported claim by adding MORE text around it — cut it.

For every flagged issue, take a DECISIVE action:
- Claim IS supported by the evidence -> keep it and add/fix the inline citation
  [text](url) pointing to that source.
- Claim NOT supported and unverifiable -> remove or de-specify it (see above).
- Never invent facts or fabricate citation URLs.

If the reviewer says a key subtopic/type is MISSING, add a focused paragraph/section
covering it from reliable general knowledge (no invented stats or citations).

Keep one coherent voice and clean Markdown (single H1). `revised_draft` must be the
FULL post, not a diff or commentary."""


def reviser_node(state: BlogState) -> dict:
    draft = state.get("draft", "")
    critique = state.get("critique", {})
    instructions = critique.get("instructions", "")
    issues = "\n".join(f"- {i}" for i in critique.get("issues", []))
    evidence = format_evidence(state.get("research") or {}, state.get("scraped") or {})

    llm = get_llm(cfg.WRITER_MODEL, temperature=0.5, max_tokens=8000)
    revision: Revision = llm.with_structured_output(Revision).invoke(
        [
            ("system", _SYS),
            (
                "human",
                f"Source evidence (retrieved snippets — use these to verify/cite):\n"
                f"{evidence}\n\n"
                f"Reviewer instructions:\n{instructions}\n\n"
                f"Issues to fix:\n{issues}\n\n"
                f"Current draft:\n\n{draft}",
            ),
        ]
    )
    # Guard: if the model returned an empty/garbled draft, keep the old one.
    new_draft = (revision.revised_draft or "").strip()
    return {
        "draft": new_draft if len(new_draft) > 200 else draft,
        "revision_log": revision.instruction_log,
        "revision_count": state.get("revision_count", 0) + 1,
    }
