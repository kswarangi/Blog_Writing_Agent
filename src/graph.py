"""LangGraph assembly — the orchestrator.

Flow:
    START -> scoping -> planner -> (fan-out) section_worker* -> stitch
          -> critic -> {reviser -> critic}*  -> formatter -> save -> END

The fan-out uses the ``Send`` API to launch one section_worker per section in
parallel. The critic->reviser cycle is the evaluator-optimizer reflection loop,
bounded by QUALITY_THRESHOLD and MAX_REVISIONS.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .nodes.critic import critic_node, route_after_critic
from .nodes.formatter import formatter_node, save_node
from .nodes.planner import planner_node
from .nodes.reviser import reviser_node
from .nodes.scoping import scoping_node
from .nodes.section_worker import section_worker
from .nodes.stitch import stitch_node
from .state import BlogState


def fan_out_to_workers(state: BlogState):
    """Conditional edge: dispatch one parallel worker per outline section."""
    sections = state.get("outline") or []
    return [
        Send(
            "section_worker",
            {
                "section": s,
                "topic": state["topic"],
                "brief": state.get("brief", {}),
                "keywords": state.get("keywords", []),
                "scoping_notes": state.get("scoping_notes", ""),
            },
        )
        for s in sections
    ]


def build_graph():
    builder = StateGraph(BlogState)

    builder.add_node("scoping", scoping_node)
    builder.add_node("planner", planner_node)
    builder.add_node("section_worker", section_worker)
    builder.add_node("stitch", stitch_node)
    builder.add_node("critic", critic_node)
    builder.add_node("reviser", reviser_node)
    builder.add_node("formatter", formatter_node)
    builder.add_node("save", save_node)

    builder.add_edge(START, "scoping")
    builder.add_edge("scoping", "planner")
    builder.add_conditional_edges("planner", fan_out_to_workers, ["section_worker"])
    builder.add_edge("section_worker", "stitch")
    builder.add_edge("stitch", "critic")
    builder.add_conditional_edges(
        "critic", route_after_critic, {"reviser": "reviser", "formatter": "formatter"}
    )
    builder.add_edge("reviser", "critic")
    builder.add_edge("formatter", "save")
    builder.add_edge("save", END)

    return builder.compile()


# Module-level compiled graph (also what `langgraph dev` can import).
graph = build_graph()
