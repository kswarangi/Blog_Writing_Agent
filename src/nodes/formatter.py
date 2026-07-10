"""SEO & Formatter + Save — the production step.

Generates web-ready metadata (title, meta description, slug, tags) via structured
output, assembles the final `.md`/`.mdx` deterministically (frontmatter + body +
a de-duplicated Sources section built from collected research), and writes the file.
"""
from __future__ import annotations

import os
from datetime import date

from slugify import slugify

from .. import config as cfg
from ..llm import get_llm
from ..state import BlogState, FrontMatter
from ..tools.search import dedupe_sources

_SYS = """You are an SEO editor. Given a finished blog post, produce publication
metadata: a compelling title, an SEO meta description (<=160 chars), a url-safe
slug, and 3-6 tags. Base them on the actual content and the provided keywords."""


def formatter_node(state: BlogState) -> dict:
    # Ship the BEST-scored draft the loop ever saw, not whichever it ended on
    # (critic scores oscillate; the last draft is not always the best one).
    draft = state.get("best_draft") or state.get("draft", "")
    keywords = state.get("keywords", [])
    llm = get_llm(cfg.FAST_MODEL, temperature=0.3, max_tokens=600)
    fm: FrontMatter = llm.with_structured_output(FrontMatter).invoke(
        [
            ("system", _SYS),
            ("human", f"Keywords: {keywords}\n\nPost:\n\n{draft[:6000]}"),
        ]
    )

    slug = slugify(fm.slug or fm.title)
    tags = fm.tags or keywords[:5]

    # Collect all sources across sections for a Sources section.
    all_sources: list[dict] = []
    for src_list in (state.get("research") or {}).values():
        all_sources.extend(src_list or [])
    all_sources.extend(state.get("scoping_sources") or [])
    all_sources = dedupe_sources([s for s in all_sources if s.get("url")])

    sources_md = ""
    if all_sources:
        lines = "\n".join(
            f"- [{s.get('title') or s['url']}]({s['url']})" for s in all_sources
        )
        sources_md = f"\n\n## Sources\n\n{lines}\n"

    frontmatter = (
        "---\n"
        f'title: "{fm.title}"\n'
        f'description: "{fm.description}"\n'
        f"slug: \"{slug}\"\n"
        f"date: {date.today().isoformat()}\n"
        f"tags: [{', '.join(tags)}]\n"
        "---\n\n"
    )
    final = frontmatter + draft.strip() + sources_md
    return {"final_markdown": final, "output_path": f"{slug}.md"}


def save_node(state: BlogState) -> dict:
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    filename = state.get("output_path") or "post.md"
    path = os.path.join(cfg.OUTPUT_DIR, filename)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(state.get("final_markdown", ""))
    return {"output_path": path}
