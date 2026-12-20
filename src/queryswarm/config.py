"""Central settings. Override any of them with environment variables."""

import os

# Which API runs the agents: "claude" or "gemini".
PROVIDER = os.getenv("QUERYSWARM_PROVIDER", "claude").strip().lower()

MODEL = os.getenv("QUERYSWARM_MODEL", "claude-opus-5-5")

# Server-side refusal fallback: if a safety classifier declines a request,
# the API re-runs it on Anthropic's recommended fallback model in the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

MAX_PARALLEL_AGENTS = int(os.getenv("QUERYSWARM_MAX_PARALLEL", "4"))
MAX_AGENT_TURNS = int(os.getenv("QUERYSWARM_MAX_AGENT_TURNS", "10"))
MAX_TASKS = int(os.getenv("QUERYSWARM_MAX_TASKS", "8"))

# Claude Opus 5.5 list prices, USD per million tokens (for the cost estimate only).
PRICE_INPUT_PER_MTOK = 4.00
PRICE_OUTPUT_PER_MTOK = 20.00
PRICE_CACHE_READ_PER_MTOK = 0.20
PRICE_CACHE_WRITE_PER_MTOK = 5.00  # 1.25x input for the default 5-minute cache

# Google Gemini (QUERYSWARM_PROVIDER=gemini, key in GEMINI_API_KEY).
GEMINI_MODEL = os.getenv("QUERYSWARM_GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_JUDGE_MODEL = os.getenv("QUERYSWARM_GEMINI_JUDGE_MODEL", "gemini-decision-2")
# Requests per minute: set this to the RPM shown for your project on AI Studio's rate limits page.
GEMINI_RPM = int(os.getenv("QUERYSWARM_GEMINI_RPM", "10"))
GEMINI_JUDGE_RPM = 100  # the free tier allows 200
# Input, output, cache read, cache write, in USD per million tokens. All zero on the free tier.
GEMINI_PRICES = (0.0, 0.0, 0.0, 0.0)

# The hosted web search tool exists only on the Claude API.
WEB_SEARCH = PROVIDER == "claude"
