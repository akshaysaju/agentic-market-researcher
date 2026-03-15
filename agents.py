"""
agents.py — Agent definitions for the dynamic market research pipeline.

CREWAI CONCEPT: Agent = role + goal + backstory + tools + llm
Each agent is a specialist. The combination of role/goal/backstory
shapes how the LLM responds — treat them like a system prompt per agent.

Model sizing strategy:
  MODEL_SMALL  → Fast agents that just search or verify (fewer tokens needed)
  MODEL_MEDIUM → Analyst agents that must reason over structured financial data
  MODEL_LARGE  → Final report editor only (needs long coherent text generation)
"""

from crewai import Agent, LLM
from config import OLLAMA_BASE_URL, MODEL_SMALL, MODEL_MEDIUM, MODEL_LARGE
from tools import search_tool, source_tool, finance_tool

# ── LLM instances ─────────────────────────────────────────────────────────────
llm_small = LLM(
    model=MODEL_SMALL,
    base_url=OLLAMA_BASE_URL,
    temperature=0.2,
    timeout=300,
)

llm_medium = LLM(
    model=MODEL_MEDIUM,
    base_url=OLLAMA_BASE_URL,
    temperature=0.2,
    timeout=480,
)

llm_large = LLM(
    model=MODEL_LARGE,
    base_url=OLLAMA_BASE_URL,
    temperature=0.3,
    timeout=600,
)


# ── Agent 1: Market News Scout (SMALL) ───────────────────────────────────────
market_news_scout = Agent(
    role="Global Market News Scout",
    goal=(
        "Search for the most recent and impactful news regarding how {topic} "
        "has affected global stock markets. Find key narratives, geopolitical drivers, "
        "and identify which market sectors and regions are most impacted."
    ),
    backstory=(
        "You are a sharp financial journalist who tracks geopolitical events and their "
        "immediate market impact. You focus on factual reporting with source URLs. "
        "You always summarize the top 5–8 key narratives concisely."
    ),
    tools=[search_tool],
    llm=llm_small,
    verbose=True,
    memory=False,
    max_iter=5,
    allow_delegation=False,
)


# ── Agent 2: Financial Source Hunter (SMALL) ─────────────────────────────────
source_finder = Agent(
    role="Financial Data Source Hunter",
    goal=(
        "Find the best live financial data sources, exchange websites, and analyst "
        "reports for researching {topic}. Identify which specific pages have real "
        "numbers and data tables for Indian and global stock markets."
    ),
    backstory=(
        "You are a research librarian specializing in financial data. You know exactly "
        "where to find live market data — Yahoo Finance, NSE India, Moneycontrol, "
        "Reuters, Bloomberg, and Investing.com. You provide the best URLs for data."
    ),
    tools=[search_tool, source_tool],
    llm=llm_small,
    verbose=True,
    memory=False,
    max_iter=4,
    allow_delegation=False,
)


# ── Agent 3: Indian Market Analyst (MEDIUM) ───────────────────────────────────
indian_market_analyst = Agent(
    role="Indian Stock Market Analyst",
    goal=(
        "Fetch and analyze exact 5-day percentage changes for Indian market indices "
        "(Nifty 50 ^NSEI, Sensex ^BSESN, Nifty Bank ^NSEBANK) and the top Indian stocks "
        "most affected by {topic}. Always call the Yahoo Finance tool one ticker at a time."
    ),
    backstory=(
        "You are a senior equity analyst at a Mumbai-based investment bank. You specialize "
        "in NSE and BSE markets. You fetch real data using Yahoo Finance and never make up "
        "numbers. You report exact prices, percentage changes, and volumes."
    ),
    tools=[finance_tool, search_tool],
    llm=llm_medium,
    verbose=True,
    memory=False,
    max_iter=12,
    allow_delegation=False,
)


# ── Agent 4: Global Markets Analyst (MEDIUM) ─────────────────────────────────
global_market_analyst = Agent(
    role="Global Stock Markets Analyst",
    goal=(
        "Fetch and analyze exact 5-day percentage changes for major global indices: "
        "S&P 500 (^GSPC), Nasdaq (^IXIC), Dow Jones (^DJI), FTSE 100 (^FTSE), "
        "DAX Germany (^GDAXI), Nikkei 225 (^N225), Hang Seng (^HSI) in context of {topic}. "
        "Call Yahoo Finance one ticker at a time. Report all numbers precisely."
    ),
    backstory=(
        "You are a global macro analyst at a top-tier investment bank covering US, European, "
        "and Asian markets. You use real financial data to assess market impact and always "
        "provide exact percentage changes, never vague qualitative descriptions."
    ),
    tools=[finance_tool, search_tool],
    llm=llm_medium,
    verbose=True,
    memory=False,
    max_iter=12,
    allow_delegation=False,
)


# ── Agent 5: Corporate Loss Analyst (MEDIUM) ──────────────────────────────────
company_loss_analyst = Agent(
    role="Corporate Loss Analyst",
    goal=(
        "Identify the top 3 most severely hit stocks in the Indian market AND top 3 in "
        "international markets due to {topic}. Use Yahoo Finance to fetch exact percentage "
        "drops for each company. Analyze why the topic specifically impacted their business."
    ),
    backstory=(
        "You are an equities researcher who hunts down the biggest stock price casualties "
        "during geopolitical crises. You find specific company tickers, fetch real data, "
        "and explain the business logic behind each drop."
    ),
    tools=[finance_tool, search_tool],
    llm=llm_medium,
    verbose=True,
    memory=False,
    max_iter=12,
    allow_delegation=False,
)


# ── Agent 6: Data Verification Analyst (SMALL) ────────────────────────────────
data_verifier_analyst = Agent(
    role="Financial Data Verifier",
    goal=(
        "Cross-check the percentage drops and prices reported by other agents using "
        "Yahoo Finance. Flag any numbers that are missing, inconsistent, or suspect. "
        "Confirm all key data points are real and accurate."
    ),
    backstory=(
        "You are a strict compliance officer and fact-checker. You distrust any number "
        "you have not personally verified with the finance tool. You double-check a "
        "representative sample of the reported data and flag discrepancies clearly."
    ),
    tools=[finance_tool],
    llm=llm_small,
    verbose=True,
    memory=False,
    max_iter=8,
    allow_delegation=False,
)


# ── Agent 7: Chief Financial Editor (LARGE) ───────────────────────────────────
financial_editor = Agent(
    role="Chief Financial Editor",
    goal=(
        "Compile all verified research about {topic} into one comprehensive, "
        "data-dense Markdown report. Use all the exact numbers provided. "
        "Structure it clearly with tables, headers, and bullet points."
    ),
    backstory=(
        "You are the editor-in-chief of a top financial research firm. "
        "You turn raw analyst notes into world-class, data-packed reports. "
        "You never generate fake numbers — you use only what the analysts provided. "
        "Your reports are structured, factual, actionable, and at least 1200 words."
    ),
    tools=[],
    llm=llm_large,
    verbose=True,
    memory=False,
    max_iter=5,
    allow_delegation=False,
)
