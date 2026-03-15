"""
config.py — Central configuration for the CrewAI dynamic research pipeline.
Change model names, topic, and paths here; everything else picks them up automatically.
"""

import os

# Disable CrewAI telemetry to prevent NameResolutionError and background thread crashes
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"

# ── Ollama (local LLM server) ─────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"

# ── Model assignments by complexity ──────────────────────────────────────────
# Small: news scouting, source finding, verification (good tool-calling accuracy)
MODEL_SMALL  = "ollama/qwen3.5:4b"

# Medium: regional market analysts and company loss analyst
MODEL_MEDIUM = "ollama/qwen3.5:4b"

# Large: final report editor only (needs long coherent output)
MODEL_LARGE  = "ollama/qwen3.5:latest"

# ── Research Topic ────────────────────────────────────────────────────────────
# Overridden at runtime by: python main.py "your topic here"
RESEARCH_TOPIC = "Iran war impact on global stock markets"

# ── Output ────────────────────────────────────────────────────────────────────
OUTPUT_FILE = "market_research_report.md"
