"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          AI IMPACT GLOBAL RESEARCHER — CrewAI + Ollama (Full Demo)          ║
║  Covers: Agents, Tasks, Crew, Tools, Memory, Callbacks, Human Input,        ║
║          Sequential & Hierarchical Process, Output Parsing, File Output      ║
╚══════════════════════════════════════════════════════════════════════════════╝

SETUP:
------
1. Install Ollama:       https://ollama.com/download
2. Pull a model:         ollama pull llama3          (or mistral / gemma3 / deepseek-r1)
3. Install dependencies: pip install 'crewai[tools]' duckduckgo-search
4. Run:                  python ai_impact_researcher.py

Everything is FREE & OPEN SOURCE. No paid API keys needed.
"""

# ──────────────────────────────────────────────────────────────────────────────
# 0. IMPORTS
# ──────────────────────────────────────────────────────────────────────────────
import os
import json
from datetime import datetime
from typing import Any

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool                        # For custom tools
from crewai_tools import (
    SerperDevTool,                                       # Web search (free tier)
    FileReadTool,                                        # Read local files
    FileWriterTool,                                      # Write output to file
    TXTSearchTool,                                       # Search inside text files
)
from pydantic import BaseModel, Field

# ──────────────────────────────────────────────────────────────────────────────
# 1. CONFIGURATION — change model name here if needed
# ──────────────────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME      = "ollama/qwen3:4b"          # Try: ollama/mistral  ollama/gemma3  ollama/deepseek-r1

# Optional: DuckDuckGo needs no key. If you also have a free Serper key, put it here.
# os.environ["SERPER_API_KEY"] = "your_free_key_from_serper.dev"

# Output file path
OUTPUT_FILE = "ai_impact_report.md"

# ──────────────────────────────────────────────────────────────────────────────
# 2. LLM SETUP  (CrewAI LLM wrapper around Ollama via LiteLLM)
# ──────────────────────────────────────────────────────────────────────────────
llm = LLM(
    model=MODEL_NAME,
    base_url=OLLAMA_BASE_URL,
    temperature=0.3,          # Lower = more factual
    timeout=300,              # Seconds to wait for Ollama response
    # max_tokens=4096,        # Uncomment to cap response length
)

# ──────────────────────────────────────────────────────────────────────────────
# 3. CUSTOM TOOL — demonstrates how to build your own CrewAI tool
#    This tool fetches trending AI news from DuckDuckGo (no API key needed)
# ──────────────────────────────────────────────────────────────────────────────
class DuckDuckGoSearchTool(BaseTool):
    """
    CREWAI CONCEPT: Custom Tool
    Tools give agents the ability to interact with the outside world.
    Any agent assigned this tool can call it during task execution.
    """
    name: str        = "DuckDuckGo AI News Search"
    description: str = (
        "Searches DuckDuckGo for the latest AI product news and their impact "
        "on the global IT sector. Input: a search query string."
    )

    def _run(self, query: str) -> str:
        try:
            from duckduckgo_search import DDGS
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=8):
                    results.append(
                        f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}\n"
                    )
            return "\n---\n".join(results) if results else "No results found."
        except Exception as e:
            return f"Search error: {str(e)}. Make sure duckduckgo-search is installed."


class CountryITDataTool(BaseTool):
    """
    CREWAI CONCEPT: Structured Data Tool
    Returns structured mock data about IT sector sizes per country.
    In a real project, this could call a REST API or query a database.
    """
    name: str        = "Country IT Sector Data"
    description: str = (
        "Returns IT sector statistics and AI adoption data for major countries. "
        "Input: country name (e.g. 'India', 'USA', 'China') or 'all' for full list."
    )

    # Static dataset — extend this with real API calls as needed
    _data: dict = {
        "USA":    {"it_gdp_pct": 8.7,  "ai_investment_bn": 67.2, "top_companies": ["Google","Microsoft","OpenAI","Meta","Amazon"]},
        "China":  {"it_gdp_pct": 7.1,  "ai_investment_bn": 15.2, "top_companies": ["Baidu","Alibaba","Huawei","ByteDance","Tencent"]},
        "India":  {"it_gdp_pct": 7.4,  "ai_investment_bn": 6.1,  "top_companies": ["Infosys","TCS","Wipro","HCL","Tech Mahindra"]},
        "EU":     {"it_gdp_pct": 4.5,  "ai_investment_bn": 9.8,  "top_companies": ["SAP","ASML","Ericsson","Capgemini","Siemens"]},
        "UK":     {"it_gdp_pct": 6.2,  "ai_investment_bn": 4.3,  "top_companies": ["DeepMind","ARM","Darktrace","Sage","BT"]},
        "Japan":  {"it_gdp_pct": 5.9,  "ai_investment_bn": 3.7,  "top_companies": ["SoftBank","Fujitsu","NEC","Sony","Hitachi"]},
        "Canada": {"it_gdp_pct": 5.1,  "ai_investment_bn": 2.9,  "top_companies": ["Shopify","OpenText","BlackBerry","CGI","Cohere"]},
        "Israel": {"it_gdp_pct": 18.0, "ai_investment_bn": 2.4,  "top_companies": ["Check Point","Mobileye","WalkMe","CyberArk","Wiz"]},
    }

    def _run(self, country: str) -> str:
        country = country.strip().title()
        if country == "All":
            return json.dumps(self._data, indent=2)
        if country in self._data:
            return json.dumps({country: self._data[country]}, indent=2)
        return f"No data found for '{country}'. Available: {list(self._data.keys())}"


# ──────────────────────────────────────────────────────────────────────────────
# 4. STRUCTURED OUTPUT SCHEMA  (Pydantic)
#    CREWAI CONCEPT: output_pydantic — force agent output into a typed structure
# ──────────────────────────────────────────────────────────────────────────────
class CountryImpactReport(BaseModel):
    country: str                        = Field(..., description="Country name")
    key_ai_products: list[str]          = Field(..., description="Top AI products affecting this country")
    it_sector_impact: str               = Field(..., description="How AI is reshaping the IT sector")
    job_market_effect: str              = Field(..., description="Effect on jobs")
    top_companies_adapting: list[str]   = Field(..., description="Companies leading AI adoption")
    risk_level: str                     = Field(..., description="Low / Medium / High disruption risk")


# ──────────────────────────────────────────────────────────────────────────────
# 5. TOOLS REGISTRY
# ──────────────────────────────────────────────────────────────────────────────
search_tool   = DuckDuckGoSearchTool()
country_tool  = CountryITDataTool()
file_writer   = FileWriterTool()        # Built-in: writes content to a file
file_reader   = FileReadTool()          # Built-in: reads a local file


# ──────────────────────────────────────────────────────────────────────────────
# 6. CALLBACK FUNCTION
#    CREWAI CONCEPT: step_callback / task_callback
#    Runs after every agent step — useful for logging, UI updates, etc.
# ──────────────────────────────────────────────────────────────────────────────
def step_callback(agent_output: Any) -> None:
    """Called after every agent action step."""
    print(f"\n{'─'*60}")
    print(f"[STEP CALLBACK] Agent completed a step at {datetime.now().strftime('%H:%M:%S')}")
    if hasattr(agent_output, 'tool'):
        print(f"  Tool used : {agent_output.tool}")
    if hasattr(agent_output, 'tool_input'):
        print(f"  Tool input: {str(agent_output.tool_input)[:120]}...")
    print(f"{'─'*60}\n")


def task_callback(task_output: Any) -> None:
    """Called after every task completes."""
    print(f"\n{'═'*60}")
    print(f"[TASK CALLBACK] Task finished → {str(task_output)[:200]}...")
    print(f"{'═'*60}\n")


# ──────────────────────────────────────────────────────────────────────────────
# 7. AGENTS
#    CREWAI CONCEPT: Agent = role + goal + backstory + tools + llm
#    Key params:
#      allow_delegation  — can pass subtasks to other agents
#      max_iter          — max reasoning iterations before giving up
#      memory            — gives agent short-term memory across tasks
#      human_input       — pauses and asks the user for input mid-task
#      verbose           — prints thinking steps
# ──────────────────────────────────────────────────────────────────────────────

# AGENT 1 — Searches for latest AI product news globally
news_scout = Agent(
    role="AI News Scout",
    goal=(
        "Find the latest AI products launched globally in the past 6 months "
        "and summarize how they are disrupting the IT industry."
    ),
    backstory=(
        "You are a razor-sharp tech journalist who tracks every new AI product launch. "
        "You focus on real-world business impact, not hype. You always cite sources."
    ),
    tools=[search_tool],
    llm=llm,
    verbose=True,
    memory=True,                  # CONCEPT: short-term memory within the crew run
    max_iter=5,
    allow_delegation=False,       # This agent works alone
    step_callback=step_callback,
)

# AGENT 2 — Analyses country-wise impact
country_analyst = Agent(
    role="Country IT Impact Analyst",
    goal=(
        "Analyse how new AI products are affecting the IT sectors of USA, India, "
        "China, EU, UK, Japan, Canada, and Israel. Provide data-backed insights."
    ),
    backstory=(
        "You are a senior economist specialising in technology policy. "
        "You blend macroeconomic data with on-the-ground market intelligence. "
        "You always structure your findings clearly with numbers and examples."
    ),
    tools=[search_tool, country_tool],
    llm=llm,
    verbose=True,
    memory=True,
    max_iter=7,
    allow_delegation=True,        # CONCEPT: can ask other agents for help
    step_callback=step_callback,
)

# AGENT 3 — Dives into company-level impact
company_analyst = Agent(
    role="Tech Company Strategy Analyst",
    goal=(
        "Research how major IT companies (Google, Microsoft, Infosys, TCS, Huawei, "
        "SAP, etc.) are responding to the new wave of AI products — winners and losers."
    ),
    backstory=(
        "You are a Wall Street tech analyst who covers global IT giants. "
        "You identify strategic pivots, layoffs, new product bets, and market share shifts "
        "caused by AI disruption. You write in crisp, business-analyst style."
    ),
    tools=[search_tool, country_tool],
    llm=llm,
    verbose=True,
    memory=True,
    max_iter=7,
    allow_delegation=True,
    step_callback=step_callback,
)

# AGENT 4 — Synthesises everything into a polished report
chief_editor = Agent(
    role="Chief Research Editor",
    goal=(
        "Synthesise all research into one comprehensive, well-structured Markdown report "
        "covering: AI product trends → country impact → company impact → future outlook."
    ),
    backstory=(
        "You are the editor-in-chief of a top tech research firm. "
        "You turn raw analyst notes into world-class reports that C-suite executives read. "
        "Your reports are always structured, insightful, and actionable."
    ),
    tools=[file_writer],          # Writes the final report to disk
    llm=llm,
    verbose=True,
    memory=True,
    max_iter=5,
    allow_delegation=False,
    step_callback=step_callback,
)


# ──────────────────────────────────────────────────────────────────────────────
# 8. TASKS
#    CREWAI CONCEPT: Task = description + expected_output + agent
#    Key params:
#      context           — list of tasks whose output feeds into this task
#      output_pydantic   — force structured output (Pydantic model)
#      output_file       — save task output directly to a file
#      human_input       — asks the user a question before the agent runs
#      async_execution   — run this task in parallel (with other async tasks)
# ──────────────────────────────────────────────────────────────────────────────

# TASK 1 — Gather AI product news
task_news = Task(
    description=(
        "Search for the most impactful AI products launched or significantly updated "
        "in the last 6 months. Focus on: LLMs, AI coding tools, AI agents, "
        "AI chips, generative AI platforms. For each product list:\n"
        "- Product name & company\n"
        "- Launch date\n"
        "- Core capability\n"
        "- Which IT sub-sectors it disrupts (cloud, services, cybersecurity, etc.)"
    ),
    expected_output=(
        "A structured list of 10–15 major AI products with impact summaries, "
        "including source URLs where possible."
    ),
    agent=news_scout,
    # CONCEPT: human_input=True would pause here and ask the user to refine scope
    # human_input=True,
)

# TASK 2 — Country-wise analysis (uses Task 1 output as context)
task_country = Task(
    description=(
        "Using the AI product list from the previous task, analyse the impact on "
        "each of these countries: USA, India, China, EU, UK, Japan, Canada, Israel.\n\n"
        "For each country cover:\n"
        "1. Which AI products are most relevant\n"
        "2. How the local IT sector is being reshaped\n"
        "3. Job market effects (roles being created vs eliminated)\n"
        "4. Government/regulatory response\n"
        "5. Top 3 companies in that country leading AI adoption\n"
        "6. Overall disruption risk: Low / Medium / High"
    ),
    expected_output=(
        "A detailed country-by-country breakdown (8 countries) "
        "with data points and concrete examples."
    ),
    agent=country_analyst,
    context=[task_news],          # CONCEPT: task_news output is injected as context
)

# TASK 3 — Company-wise analysis (uses Tasks 1 & 2 as context)
task_company = Task(
    description=(
        "Analyse how the following companies are being impacted by new AI products:\n"
        "BIG TECH: Google, Microsoft, Amazon, Meta, Apple\n"
        "IT SERVICES: Infosys, TCS, Wipro, Accenture, IBM\n"
        "HARDWARE: NVIDIA, Intel, AMD, Qualcomm, TSMC\n"
        "REGIONAL GIANTS: Huawei, Baidu, SAP, Ericsson, Fujitsu\n\n"
        "For each group cover:\n"
        "- Strategic bets on AI\n"
        "- Revenue / market share changes\n"
        "- Workforce changes due to AI\n"
        "- Who is winning vs struggling and why"
    ),
    expected_output=(
        "A company-by-company analysis grouped by sector, "
        "highlighting clear winners, losers, and companies at risk."
    ),
    agent=company_analyst,
    context=[task_news, task_country],
)

# TASK 4 — Final report synthesis + file write
task_report = Task(
    description=(
        f"Compile all research into a single, publication-quality Markdown report "
        f"titled '# Global AI Impact Report — {datetime.now().strftime('%B %Y')}'.\n\n"
        f"Structure:\n"
        f"1. Executive Summary (200 words)\n"
        f"2. Key AI Products Shaping IT (from Task 1)\n"
        f"3. Country-Wise Impact Analysis (from Task 2)\n"
        f"4. Company-Wise Impact Analysis (from Task 3)\n"
        f"5. Emerging Trends & Future Outlook\n"
        f"6. Strategic Recommendations for IT Leaders\n\n"
        f"Save the final report to: {OUTPUT_FILE}\n"
        f"Use proper Markdown: headers, tables, bullet points, bold for key terms."
    ),
    expected_output=(
        f"A complete Markdown research report saved to '{OUTPUT_FILE}'. "
        f"Minimum 1500 words. Professional tone. No fluff."
    ),
    agent=chief_editor,
    context=[task_news, task_country, task_company],
    output_file=OUTPUT_FILE,      # CONCEPT: output_file saves task result to disk
)


# ──────────────────────────────────────────────────────────────────────────────
# 9. CREW ASSEMBLY
#    CREWAI CONCEPT: Crew = agents + tasks + process + memory config
#
#    PROCESS OPTIONS:
#      Process.sequential    — tasks run one after another (most common)
#      Process.hierarchical  — a manager LLM delegates tasks dynamically
#
#    OTHER CREW PARAMS:
#      memory=True           — enables long-term memory across runs (uses embeddings)
#      embedder              — choose embedding model (default: OpenAI; here: Ollama)
#      cache=True            — caches tool results to avoid duplicate calls
#      max_rpm               — rate-limit LLM calls per minute
#      share_crew=False      — don't share crew data with CrewAI cloud
# ──────────────────────────────────────────────────────────────────────────────

crew = Crew(
    agents=[news_scout, country_analyst, company_analyst, chief_editor],
    tasks=[task_news, task_country, task_company, task_report],
    process=Process.sequential,       # Change to Process.hierarchical to see manager mode
    memory=False,                     # Disabled: CrewAI memory requires OpenAI internally
    cache=True,                       # Cache repeated tool calls
    max_rpm=20,                       # Throttle to 20 LLM calls/min (safe for local)
    share_crew=False,                 # Keep everything local
    verbose=True,
    task_callback=task_callback,
)

# ──────────────────────────────────────────────────────────────────────────────
# 10. RUN  — kickoff() starts the crew with optional dynamic inputs
#     CONCEPT: inputs dict — placeholders like {topic} in task descriptions
#              are replaced at runtime
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "█"*60)
    print("   AI IMPACT GLOBAL RESEARCHER — Powered by CrewAI + Ollama")
    print("█"*60 + "\n")

    print(f"  Model    : {MODEL_NAME}")
    print(f"  Ollama   : {OLLAMA_BASE_URL}")
    print(f"  Output   : {OUTPUT_FILE}")
    print(f"  Started  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    try:
        # ── SEQUENTIAL RUN ──────────────────────────────────────────────
        result = crew.kickoff(
            inputs={
                "report_date": datetime.now().strftime("%B %Y"),
                "focus_region": "Global",
            }
        )

        print("\n" + "█"*60)
        print("   RESEARCH COMPLETE")
        print("█"*60)
        print(f"\n Report saved to : {OUTPUT_FILE}")
        print(f" Finished at     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        # ── CREW USAGE METRICS ──────────────────────────────────────────
        # CONCEPT: crew.usage_metrics — token usage stats after the run
        print("── Usage Metrics ──────────────────────────────────────────")
        print(crew.usage_metrics)
        print("───────────────────────────────────────────────────────────\n")

        # ── PRINT FINAL OUTPUT ──────────────────────────────────────────
        print("── Final Report Preview (first 2000 chars) ─────────────────")
        print(str(result)[:2000])
        print("\n[... see full report in ai_impact_report.md ...]")

    except Exception as e:
        print(f"\n[ERROR] {e}")
        print("\nTroubleshooting:")
        print("  1. Is Ollama running?       →  ollama serve")
        print(f"  2. Is model pulled?         →  ollama pull {MODEL_NAME.split('/')[1]}")
        print("  3. Is nomic-embed-text pulled? →  ollama pull nomic-embed-text")
        print("  4. pip install 'crewai[tools]' duckduckgo-search")


# ──────────────────────────────────────────────────────────────────────────────
# 11. BONUS — HOW TO SWITCH TO HIERARCHICAL PROCESS
# ──────────────────────────────────────────────────────────────────────────────
"""
HIERARCHICAL PROCESS (uncomment and replace the crew above to try it):

manager_llm = LLM(model="ollama/llama3", base_url=OLLAMA_BASE_URL, temperature=0.1)

crew = Crew(
    agents=[news_scout, country_analyst, company_analyst, chief_editor],
    tasks=[task_news, task_country, task_company, task_report],
    process=Process.hierarchical,   # Manager LLM dynamically assigns tasks
    manager_llm=manager_llm,        # The "boss" that delegates
    memory=True,
    cache=True,
    verbose=True,
)
"""

# ──────────────────────────────────────────────────────────────────────────────
# 12. CREWAI CONCEPTS CHEAT SHEET (for learning)
# ──────────────────────────────────────────────────────────────────────────────
"""
AGENTS:
  role            → What the agent IS
  goal            → What it's trying to achieve
  backstory       → Context that shapes its behaviour
  tools           → List of Tool objects it can use
  llm             → The language model powering it
  memory          → Enables short-term memory in the crew run
  allow_delegation→ Can it ask other agents for help?
  max_iter        → Max reasoning steps (prevent infinite loops)
  human_input     → Pause and ask the user before acting
  verbose         → Print step-by-step thinking

TASKS:
  description     → What needs to be done (supports {placeholders})
  expected_output → What a good result looks like
  agent           → Which agent runs this task
  context         → List of previous tasks whose output feeds in
  output_pydantic → Enforce typed JSON output (Pydantic model)
  output_file     → Auto-save output to a file
  human_input     → Ask user to verify/add input before execution
  async_execution → Run in parallel with other async tasks
  callback        → Function called when task completes

CREW:
  agents          → List of all agents
  tasks           → List of all tasks (order matters for sequential)
  process         → sequential | hierarchical
  memory          → Long-term memory (persists between runs)
  embedder        → Embedding model for memory (use Ollama = free)
  cache           → Cache tool results
  max_rpm         → Rate limit LLM calls
  manager_llm     → LLM that acts as manager (hierarchical only)
  task_callback   → Called after each task
  verbose         → Full execution logging

TOOLS:
  BaseTool        → Base class for custom tools
  name            → Tool name (shown to the LLM)
  description     → When and how to use this tool
  _run(input)     → The actual function that runs

KICKOFF:
  crew.kickoff(inputs={...})       → Run once
  crew.kickoff_async(inputs={...}) → Run async
  crew.kickoff_for_each([...])     → Run for a list of inputs
"""