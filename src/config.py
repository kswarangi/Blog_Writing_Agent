"""Central configuration. All values overridable via environment / .env."""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

# --- Models (OpenAI) ---
FAST_MODEL = os.getenv("FAST_MODEL", "gpt-4o-mini")
WRITER_MODEL = os.getenv("WRITER_MODEL", "gpt-4o")
CRITIC_MODEL = os.getenv("CRITIC_MODEL", "gpt-4o")
# The Planner is one high-leverage call that sets the whole article's depth — use a
# strong model here even though it's "just planning".
PLANNER_MODEL = os.getenv("PLANNER_MODEL", WRITER_MODEL)

# --- Reflection loop ---
# 7.5 is the calibrated ceiling of the current writer model under the strict judge;
# keep-best ships the top draft either way. Raise via .env if using a stronger writer.
QUALITY_THRESHOLD = float(os.getenv("QUALITY_THRESHOLD", "7.5"))
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "3"))

# --- Research knobs ---
SCOPING_RESULTS = int(os.getenv("SCOPING_RESULTS", "4"))
SEARCH_RESULTS = int(os.getenv("SEARCH_RESULTS", "4"))
MAX_QUERIES_PER_SECTION = int(os.getenv("MAX_QUERIES_PER_SECTION", "3"))
USE_SCRAPE = os.getenv("USE_SCRAPE", "false").lower() == "true"

# --- Outline shape (guidance passed to the Planner) ---
MIN_SECTIONS = int(os.getenv("MIN_SECTIONS", "5"))
MAX_SECTIONS = int(os.getenv("MAX_SECTIONS", "7"))

# --- Critic evidence (faithfulness check against cached snippets) ---
CRITIC_SOURCES_PER_SECTION = int(os.getenv("CRITIC_SOURCES_PER_SECTION", "3"))
CRITIC_SNIPPET_CHARS = int(os.getenv("CRITIC_SNIPPET_CHARS", "1800"))

# --- In-Critic verification (targeted scrape only where the snippet fails) ---
MAX_VERIFY_SCRAPES = int(os.getenv("MAX_VERIFY_SCRAPES", "6"))  # total pages fetched per run (memory prevents repeats)
CRITIC_SCRAPED_CHARS = int(os.getenv("CRITIC_SCRAPED_CHARS", "8000"))

# --- Output ---
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "output")

# --- Keys (read where needed; presence gates graceful degradation) ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY", "")
