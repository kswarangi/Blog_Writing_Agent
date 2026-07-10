---
title: Autonomous Blog Agent
emoji: 📝
colorFrom: indigo
colorTo: purple
sdk: streamlit
app_file: app.py
pinned: false
---

# 📝 Autonomous Blog-Writing Agent

An agentic system (LangGraph) that **plans, researches, writes, self-critiques, and
saves a blog post** from a single chat request like *"write a blog on GenAI from
2020 to 2026."* Fully autonomous — no human in the loop — so quality is enforced by
a built-in **critic ⇄ reviser reflection loop** and citation-grounded research.

## Architecture

```
chat "blog on X"
   │
   ▼
[Scoping]      1–2 orienting searches → grounds the plan in TODAY's facts
   ▼            (research-then-plan; avoids stale outlines)
[Planner]      brief + ordered outline + per-section needs_research tags
   ▼
[Section Workers]   FAN-OUT: one parallel worker per section
   │                 → conditionally research (only if tagged), then draft its section
   ▼ (reduce)
[Stitch/Coherence]  merge sections into one post: intro/conclusion, transitions, voice
   ▼
[Critic] ⇄ [Reviser]   evaluator–optimizer loop until score ≥ threshold OR max revisions
   ▼
[SEO & Formatter]   title, meta description, slug, frontmatter, Sources
   ▼
[Save]         writes output/<slug>.md
```

**Is it multi-agent?** It's a *workflow graph* that orchestrates several specialized
LLM roles which communicate through shared state (a passed "baton"), not free-form
chat. One node — the section worker's research — is genuinely agentic (search loop).

See the full design rationale in the plan doc referenced during development.

## Project layout

```
src/
  config.py            # models, thresholds, knobs (env-overridable)
  state.py             # BlogState + Pydantic schemas + reducers
  llm.py               # LLM factory
  tools/
    search.py          # Tavily web search (graceful degradation)
    scrape.py          # Firecrawl deep scrape (optional)
  nodes/
    scoping.py         # scoping / grounding search
    planner.py         # outline + needs_research tagging
    section_worker.py  # parallel research + section draft
    stitch.py          # coherence editor (reduce)
    critic.py          # LLM-as-judge + loop router
    reviser.py         # applies critique
    formatter.py       # SEO frontmatter + save
  graph.py             # LangGraph wiring (fan-out + loop)
cli.py                 # `python cli.py "topic"`
app.py                 # `streamlit run app.py` (chat UI)
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env      # then fill in OPENAI_API_KEY (+ TAVILY_API_KEY recommended)
```

- **OPENAI_API_KEY** — required.
- **TAVILY_API_KEY** — recommended; without it the system still runs but relies on
  the model's knowledge and marks research gaps instead of citing.
- **FIRECRAWL_API_KEY** + `USE_SCRAPE=true` — optional deep scraping.

## Run

```bash
# CLI (streams progress)
python cli.py "write a blog on the Indian Premier League winners 2008 to 2026"

# Chat UI
streamlit run app.py
```

Output lands in `output/<slug>.md` with YAML frontmatter and a Sources section.

## Tuning

| Env var | Meaning | Default |
|---|---|---|
| `QUALITY_THRESHOLD` | Critic score (0–10) needed to stop revising | 8.0 |
| `MAX_REVISIONS` | Hard cap on the reflection loop | 3 |
| `SCOPING_RESULTS` / `SEARCH_RESULTS` | Results per query | 4 |
| `MAX_QUERIES_PER_SECTION` | Search calls per researched section | 3 |
| `WRITER_MODEL` / `CRITIC_MODEL` / `FAST_MODEL` | OpenAI model per role | see `.env.example` |

## Roadmap (from the design)

- Full ReAct tool-calling research loop inside the worker (v1 uses planner-provided
  queries + optional scrape).
- LangSmith tracing, checkpointer (resume/human-in-the-loop), fact-checker node,
  hero-image agent, autonomous topic discovery, CMS publishing.
