"""CLI runner: `python cli.py "write a blog on <topic>"`.

Streams node-by-node progress so you can watch plan -> research -> stitch ->
critic loop -> save happen.
"""
from __future__ import annotations

import sys

# Windows terminals default to cp1252 and choke on non-ASCII; force UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from src.graph import build_graph

_LABELS = {
    "scoping": "Scoping the topic (orienting search)...",
    "planner": "Planning outline + tagging research...",
    "section_worker": "Researching & drafting a section...",
    "stitch": "Stitching sections into one post...",
    "critic": "Critiquing the draft (verifies flagged claims on demand)...",
    "reviser": "Revising per feedback...",
    "formatter": "Adding SEO metadata & formatting...",
    "save": "Saving file...",
}


def main() -> None:
    topic = " ".join(sys.argv[1:]).strip()
    if not topic:
        topic = input("Blog topic: ").strip()
    if not topic:
        print("No topic provided.")
        return

    graph = build_graph()
    print(f"\n[*] Writing a blog on: {topic}\n" + "-" * 60)

    final_state: dict = {}
    for event in graph.stream(
        {"topic": topic, "revision_count": 0}, {"recursion_limit": 50}
    ):
        for node, update in event.items():
            print(f"  - {_LABELS.get(node, node)}")
            if node == "critic" and isinstance(update, dict):
                crit = update.get("critique", {})
                print(f"      score={crit.get('score')} passes={crit.get('passes')}")
            if isinstance(update, dict):
                final_state.update(update)

    path = final_state.get("output_path")
    print("-" * 60)
    print(f"[OK] Done. Saved to: {path}\n")


if __name__ == "__main__":
    main()
