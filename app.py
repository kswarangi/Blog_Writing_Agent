"""Streamlit chat UI — anyone types a topic; the agent drafts and hands back the file.

Run:  streamlit run app.py   (from the project root, with .env filled in)

State model (important): every generated post is stored in st.session_state.history.
Rendering reads from session_state on *every* rerun, and generation only runs when a
new topic arrives. This is why clicking the download button (which triggers a Streamlit
rerun) no longer wipes the page — the result is persisted, not transient.
"""
from __future__ import annotations

import os

import streamlit as st

# Streamlit Community Cloud supplies secrets via st.secrets. Mirror them into env vars
# BEFORE importing the backend (config.py reads os.getenv at import time). No-op locally
# / on other hosts where st.secrets is empty.
try:
    for _k, _v in st.secrets.items():
        os.environ.setdefault(_k, str(_v))
except Exception:
    pass

from src import config as cfg
from src.graph import build_graph

_LABELS = {
    "scoping": "🔎 Scoping the topic (orienting search)…",
    "planner": "🗺️ Planning the outline & tagging research…",
    "section_worker": "✍️ Researching & drafting a section…",
    "stitch": "🧵 Stitching the sections into one post…",
    "critic": "🧑‍⚖️ Critiquing (verifies flagged claims on demand)…",
    "reviser": "🛠️ Revising per feedback…",
    "formatter": "🏷️ Adding SEO metadata & formatting…",
    "save": "💾 Saving the file…",
}


def strip_frontmatter(md: str) -> tuple[str, str]:
    """Split leading YAML frontmatter from the body. Returns (body, frontmatter)."""
    if md.startswith("---"):
        parts = md.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip(), parts[1].strip()
    return md, ""


def render_post(item: dict, idx: int) -> None:
    """Render one stored result. Runs on every rerun (reads persisted state)."""
    col1, col2 = st.columns([3, 1])
    with col1:
        st.success(f"Saved to `{item['path']}`  ·  critic score: {item.get('score', '—')}")
    with col2:
        st.download_button(
            "⬇️ Download .md",
            data=item["md"],
            file_name=item["filename"],
            mime="text/markdown",
            use_container_width=True,
            key=f"dl_{idx}",  # stable, unique key so the button survives reruns
        )
    if item.get("frontmatter"):
        with st.expander("Frontmatter (title, description, slug, tags)"):
            st.code(item["frontmatter"], language="yaml")
    st.markdown("---")
    st.markdown(item["body"])


# --------------------------------------------------------------------------- #
# Page setup
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Autonomous Blog Agent", page_icon="📝", layout="centered")

# Optional password gate: set APP_PASSWORD (e.g. as a HF Space secret) to require a
# password before anyone can trigger paid generations. Unset = no gate (local dev).
_APP_PASSWORD = os.getenv("APP_PASSWORD", "")
if _APP_PASSWORD and not st.session_state.get("authed"):
    st.title("🔒 Autonomous Blog-Writing Agent")
    with st.form("login"):
        entered = st.text_input("Password", type="password")
        if st.form_submit_button("Enter"):
            if entered == _APP_PASSWORD:
                st.session_state.authed = True
                st.rerun()
            else:
                st.error("Wrong password.")
    st.stop()

st.title("📝 Autonomous Blog-Writing Agent")
st.caption(
    "Ask for a blog on any topic — it plans, researches, writes, self-critiques, "
    "and hands you a ready-to-publish Markdown file."
)

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. **Scoping** — grounds the plan in fresh facts\n"
        "2. **Planner** — expert outline + research tags\n"
        "3. **Section Workers** — research + draft in parallel\n"
        "4. **Stitch** — merge into one coherent post\n"
        "5. **Critic ⇄ Reviser** — self-verifying quality loop\n"
        "6. **Format & Save** — SEO frontmatter → `.md`"
    )
    st.divider()
    st.caption("**Config**")
    st.write(
        f"- Writer/Critic model: `{cfg.WRITER_MODEL}`\n"
        f"- Quality threshold: `{cfg.QUALITY_THRESHOLD}`\n"
        f"- Max revisions: `{cfg.MAX_REVISIONS}`"
    )
    if not cfg.OPENAI_API_KEY:
        st.error("OPENAI_API_KEY is not set — add it to `.env`.")
    if not cfg.TAVILY_API_KEY:
        st.warning("No TAVILY_API_KEY — research is skipped (parametric only).")
    st.divider()
    if st.session_state.get("history") and st.button("🗑️ Clear conversation"):
        st.session_state.history = []
        st.rerun()

# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
if "history" not in st.session_state:
    st.session_state.history = []

# Render everything we've already produced (persists across reruns / downloads).
for idx, item in enumerate(st.session_state.history):
    with st.chat_message("user"):
        st.write(item["topic"])
    with st.chat_message("assistant"):
        render_post(item, idx)

# --------------------------------------------------------------------------- #
# New request
# --------------------------------------------------------------------------- #
topic = st.chat_input("e.g. write a blog on graph modeling")

if topic:
    with st.chat_message("user"):
        st.write(topic)

    with st.chat_message("assistant"):
        status = st.status("Working…", expanded=True)
        final_state: dict = {}
        try:
            for event in st.session_state.graph.stream(
                {"topic": topic, "revision_count": 0}, {"recursion_limit": 50}
            ):
                for node, update in event.items():
                    status.write(_LABELS.get(node, node))
                    if node == "critic" and isinstance(update, dict):
                        crit = update.get("critique", {}) or {}
                        status.write(
                            f"   → score {crit.get('score')} / passes {crit.get('passes')}"
                        )
                    if isinstance(update, dict):
                        final_state.update(update)
            status.update(label="Done ✅", state="complete", expanded=False)
        except Exception as exc:  # noqa: BLE001 - surface any failure to the user
            status.update(label="Failed ❌", state="error")
            st.error(f"Something went wrong: {exc}")
            st.stop()

        md = final_state.get("final_markdown", "")
        if not md:
            st.error("No content was produced.")
            st.stop()

        path = final_state.get("output_path", "post.md")
        body, frontmatter = strip_frontmatter(md)
        item = {
            "topic": topic,
            "md": md,
            "path": path,
            "filename": os.path.basename(path),
            "body": body,
            "frontmatter": frontmatter,
            "score": (final_state.get("critique", {}) or {}).get("score", "—"),
        }
        # Persist BEFORE rendering, so the result survives future reruns (downloads).
        st.session_state.history.append(item)
        render_post(item, len(st.session_state.history) - 1)
