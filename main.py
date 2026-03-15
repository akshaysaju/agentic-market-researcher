"""
main.py — Entry point for the dynamic market research pipeline.

Usage:
    python main.py                                    # Uses default topic from config.py
    python main.py "Iran war impact on markets"       # Custom topic
    python main.py "US Fed rate hike global markets"  # Any topic works!

The {topic} placeholder in all task descriptions is replaced at runtime
with whatever topic you pass here.
"""

import sys
from datetime import datetime
from crew import crew
from config import MODEL_SMALL, MODEL_MEDIUM, MODEL_LARGE, OLLAMA_BASE_URL, OUTPUT_FILE, RESEARCH_TOPIC


def main():
    # ── Determine topic ────────────────────────────────────────────────────────
    topic = " ".join(sys.argv[1:]).strip() if len(sys.argv) > 1 else RESEARCH_TOPIC

    # ── Startup banner ─────────────────────────────────────────────────────────
    print("\n" + "█" * 68)
    print("   DYNAMIC MARKET RESEARCHER — Powered by CrewAI + Ollama")
    print("█" * 68)
    print(f"\n  Topic    : {topic}")
    print(f"  Ollama   : {OLLAMA_BASE_URL}")
    print(f"  Output   : {OUTPUT_FILE}")
    print(f"  Start    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    print("  Model assignments:")
    print(f"    📰 News Scout + Source Finder + Verifier  →  {MODEL_SMALL}")
    print(f"    📊 Indian + Global + Company Analysts     →  {MODEL_MEDIUM}")
    print(f"    📝 Chief Financial Editor (report only)   →  {MODEL_LARGE}")
    print("\n" + "─" * 68)

    try:
        result = crew.kickoff(
            inputs={
                "topic": topic,
                "report_date": datetime.now().strftime("%B %Y"),
            }
        )

        print("\n" + "█" * 68)
        print("   RESEARCH COMPLETE")
        print("█" * 68)
        print(f"\n  Report   : {OUTPUT_FILE}")
        print(f"  Done     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        print("── Usage Metrics ─────────────────────────────────────────────────")
        print(crew.usage_metrics)
        print("──────────────────────────────────────────────────────────────────\n")

        report_text = str(result)
        print("── Report Preview (first 1500 chars) ─────────────────────────────")
        print(report_text[:1500])
        if len(report_text) > 1500:
            print(f"\n[... full report saved to {OUTPUT_FILE} ...]")

    except Exception as e:
        print(f"\n[ERROR] {e}\n")
        print("Troubleshooting:")
        print("  1. Is Ollama running?        →  ollama serve")
        print(f"  2. Models pulled?            →  ollama pull {MODEL_SMALL.split('/')[-1]}")
        print(f"                                   ollama pull {MODEL_MEDIUM.split('/')[-1]}")
        print(f"                                   ollama pull {MODEL_LARGE.split('/')[-1]}")
        print("  3. Dependencies installed?   →  pip install 'crewai[tools]' duckduckgo-search yfinance")


if __name__ == "__main__":
    main()
