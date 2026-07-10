"""Shared graph state + structured schemas.

The graph is a *workflow* (control flow defined by us) that passes a single
``BlogState`` baton between specialized LLM roles. Parallel section workers write
into ``research`` / ``section_drafts`` via dict-merging reducers.
"""
from __future__ import annotations

from typing import Annotated, TypedDict

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Reducers (how concurrent updates to a channel are combined)
# --------------------------------------------------------------------------- #
def merge_dicts(left: dict | None, right: dict | None) -> dict:
    """Shallow-merge two dicts. Parallel workers write disjoint section ids."""
    out = dict(left or {})
    out.update(right or {})
    return out


# --------------------------------------------------------------------------- #
# Structured schemas (used with LLM structured output)
# --------------------------------------------------------------------------- #
class Brief(BaseModel):
    audience: str = Field(description="Who this post is for")
    tone: str = Field(description="Voice/tone, e.g. 'informative, lightly conversational'")
    angle: str = Field(description="The specific angle / thesis of the post")
    goal: str = Field(default="", description="What the reader should take away")


class Section(BaseModel):
    id: str = Field(description="Stable slug id, e.g. 'problem', 'implementation', 'trade-offs'")
    title: str = Field(description="Section heading")
    goal: str = Field(
        description="ONE sentence: what the reader can DO or UNDERSTAND after this section"
    )
    bullets: list[str] = Field(
        description="3-5 concrete, non-overlapping subpoints to cover, in order. Each must be "
        "actionable/testable and start with a verb (build / compare / measure / verify / "
        "implement) — never 'explain X' or 'discuss X'."
    )
    target_words: int = Field(
        description="Word count the planner chooses for THIS section (size it to the content)"
    )
    needs_research: bool = Field(
        default=False,
        description="True if the section needs fresh/external facts beyond model knowledge",
    )
    research_reason: str = Field(default="", description="Why research is / isn't needed")
    research_queries: list[str] = Field(
        default_factory=list, description="1-3 web search queries if research is needed"
    )


class Outline(BaseModel):
    brief: Brief
    keywords: list[str] = Field(default_factory=list)
    sections: list[Section]


class Critique(BaseModel):
    score: float = Field(description="Overall quality 0-10")
    passes: bool = Field(description="True if the draft is publish-ready")
    issues: list[str] = Field(default_factory=list, description="Concrete problems found")
    instructions: str = Field(
        default="", description="Actionable revision instructions for the Reviser"
    )
    sections_needing_verification: list[str] = Field(
        default_factory=list,
        description=(
            "Section ids whose factual claims could NOT be verified from the provided "
            "evidence and warrant fetching the full source page. Use only ids from the "
            "provided section list."
        ),
    )


class Revision(BaseModel):
    instruction_log: list[str] = Field(
        description="One entry PER reviewer instruction: restate it in a few words, then "
        "state exactly what you did about it (e.g. \"remove 89% cost claim -> DELETED from "
        "'Current Data'\"). Every instruction must appear here — no skipping."
    )
    revised_draft: str = Field(description="The FULL revised post in Markdown (single H1)")


class FrontMatter(BaseModel):
    title: str
    description: str = Field(description="SEO meta description, <=160 chars")
    slug: str = Field(description="url-safe-slug")
    tags: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Graph state
# --------------------------------------------------------------------------- #
class BlogState(TypedDict, total=False):
    topic: str                                   # from the chat trigger
    scoping_notes: str                           # grounded summary from scoping search
    scoping_sources: list[dict]                  # raw scoping search hits
    brief: dict                                  # Brief.model_dump()
    outline: list[dict]                          # [Section.model_dump(), ...] (ordered)
    keywords: list[str]
    research: Annotated[dict, merge_dicts]       # section_id -> [source dict, ...]
    section_drafts: Annotated[dict, merge_dicts] # section_id -> markdown string
    scraped: Annotated[dict, merge_dicts]        # section_id -> full page text (verifier)
    draft: str                                   # assembled / revised markdown
    critique: dict                               # Critique.model_dump()
    revision_count: int
    verification_count: int                      # how many scrape->recheck cycles ran
    revision_log: list                           # reviser's per-instruction actions (observability)
    best_draft: str                              # highest-scored draft seen so far
    best_score: float                            # its score (formatter ships best, not last)
    final_markdown: str
    output_path: str


class WorkerInput(TypedDict):
    """Payload a single fan-out section worker receives via ``Send``."""
    section: dict
    topic: str
    brief: dict
    keywords: list
    scoping_notes: str
