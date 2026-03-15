"""
crew.py — Crew assembly for the dynamic market research pipeline.

CREWAI CONCEPT: Crew = agents + tasks + process
The Crew orchestrates execution order, manages the context chain between tasks,
and fires callbacks at each step and task boundary.

Step callback: fires after every agent action (tool call, thought step)
Task callback: fires after an entire task completes
"""

from datetime import datetime
from typing import Any
from crewai import Crew, Process
from agents import (
    market_news_scout,
    source_finder,
    indian_market_analyst,
    global_market_analyst,
    company_loss_analyst,
    data_verifier_analyst,
    financial_editor,
)
from tasks import (
    task_news,
    task_sources,
    task_indian_mkts,
    task_global_mkts,
    task_companies,
    task_verify,
    task_report,
)


# ── Callbacks ─────────────────────────────────────────────────────────────────
def step_callback(agent_output: Any) -> None:
    """
    Fires after every single agent reasoning step (tool call or thought).
    Gives real-time visibility into what each agent is doing.
    """
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"\n{'─' * 65}")
    print(f"  [{ts}] STEP COMPLETED")
    if hasattr(agent_output, "tool") and agent_output.tool:
        print(f"  🔧 Tool used  : {agent_output.tool}")
    if hasattr(agent_output, "tool_input") and agent_output.tool_input:
        inp = str(agent_output.tool_input)
        print(f"  📥 Tool input : {inp[:120]}{'...' if len(inp) > 120 else ''}")
    if hasattr(agent_output, "text") and agent_output.text:
        snippet = str(agent_output.text).strip()[:200]
        print(f"  💭 Thought    : {snippet}{'...' if len(snippet) == 200 else ''}")
    print(f"{'─' * 65}\n")


def task_callback(task_output: Any) -> None:
    """Fires after each full task completes."""
    ts = datetime.now().strftime("%H:%M:%S")
    preview = str(task_output).strip()[:300]
    print(f"\n{'═' * 65}")
    print(f"  [{ts}] ✅ TASK COMPLETE")
    print(f"  Preview: {preview}{'...' if len(preview) == 300 else ''}")
    print(f"{'═' * 65}\n")


# ── Crew ──────────────────────────────────────────────────────────────────────
crew = Crew(
    agents=[
        market_news_scout,
        source_finder,
        indian_market_analyst,
        global_market_analyst,
        company_loss_analyst,
        data_verifier_analyst,
        financial_editor,
    ],
    tasks=[
        task_news,
        task_sources,
        task_indian_mkts,
        task_global_mkts,
        task_companies,
        task_verify,
        task_report,
    ],

    # Sequential: tasks run in the order listed, each gets the previous task's output as context
    process=Process.sequential,

    # memory=False: CrewAI's memory system requires OpenAI internally — disabled for local
    memory=False,

    # cache=True: if a tool is called with the same input twice, return cached result
    cache=True,

    # max_rpm: rate-limit to avoid hammering local Ollama; 20 calls/min is safe
    max_rpm=20,

    share_crew=False,

    # tracing=True removed — causes telemetry.crewai.com NameResolutionError crashes
    # CREWAI_DISABLE_TELEMETRY is set in config.py instead

    verbose=True,
    step_callback=step_callback,  # Live per-step traces
    task_callback=task_callback,  # Summary after each task
)
