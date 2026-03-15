"""
tasks.py — Task definitions for the dynamic market research pipeline.

CREWAI CONCEPT: Task = description + expected_output + agent
Tasks describe what to do. The {topic} placeholder is replaced at runtime
with whatever topic is passed to crew.kickoff(inputs={"topic": ...}).

Task chain:
  1. task_news         → gather news and narratives
  2. task_sources      → find best live data URLs
  3. task_indian_mkts  → fetch real Indian index + stock numbers
  4. task_global_mkts  → fetch real global index numbers
  5. task_companies    → identify top worst-hit stocks with exact %
  6. task_verify       → cross-check all numbers with Yahoo Finance
  7. task_report       → compile into final Markdown report
"""

from datetime import datetime
from crewai import Task
from agents import (
    market_news_scout,
    source_finder,
    indian_market_analyst,
    global_market_analyst,
    company_loss_analyst,
    data_verifier_analyst,
    financial_editor,
)
from config import OUTPUT_FILE


# ── Task 1: News & Narratives ──────────────────────────────────────────────────
task_news = Task(
    description=(
        "Search DuckDuckGo for the most recent and impactful news about: {topic}. "
        "Focus on: (1) key geopolitical or macro events, (2) which regions/sectors are hardest hit, "
        "(3) expert analyst quotes, (4) market sentiment. "
        "Search at least 3 different queries to get broad coverage. "
        "Provide a concise summary of the top 6–8 key narratives with source URLs."
    ),
    expected_output=(
        "A structured list of 6–8 key market narratives about {topic}, each with: "
        "narrative headline, 2–3 sentence summary, and source URL."
    ),
    agent=market_news_scout,
)


# ── Task 2: Financial Source Discovery ────────────────────────────────────────
task_sources = Task(
    description=(
        "Find the best live financial data sources for researching the market impact of: {topic}. "
        "Specifically look for: (1) NSE India / BSE India data pages, (2) Yahoo Finance pages "
        "for key Indian indices, (3) Reuters/Bloomberg articles with actual percentage numbers, "
        "(4) any exchange or broker pages showing live index data. "
        "Return a list of the top 8 most useful URLs with a brief description of what data each contains."
    ),
    expected_output=(
        "A list of 8 URLs with descriptions of what financial data each source contains, "
        "ordered from most to least useful for quantitative market analysis."
    ),
    agent=source_finder,
    context=[task_news],
)


# ── Task 3: Indian Market Data ────────────────────────────────────────────────
task_indian_mkts = Task(
    description=(
        "Using the Yahoo Finance tool, fetch real 5-day price data for Indian markets in context of: {topic}. "
        "Call the tool ONE ticker at a time — do not combine tickers. Fetch in this order:\n"
        "1. Nifty 50 Index: ^NSEI\n"
        "2. Sensex Index: ^BSESN\n"
        "3. Nifty Bank Index: ^NSEBANK\n"
        "4. Search DuckDuckGo for 'top Nifty 50 biggest losers this week' to identify 3–4 specific company tickers\n"
        "5. Fetch those company tickers (e.g., ADANIPORTS.NS, TCS.NS, RELIANCE.NS) one by one\n\n"
        "IMPORTANT: Report ALL exact numbers. Do not skip any. Once you have all data, write your Final Answer."
    ),
    expected_output=(
        "A data table with exact 5-day % change, current price, 52-week range for: "
        "Nifty 50, Sensex, Nifty Bank, and at least 3 individual Indian stocks. "
        "All numbers must be real Yahoo Finance data."
    ),
    agent=indian_market_analyst,
    context=[task_news],
)


# ── Task 4: Global Markets Data ───────────────────────────────────────────────
task_global_mkts = Task(
    description=(
        "Using the Yahoo Finance tool, fetch real 5-day price data for global indices in context of: {topic}. "
        "Call the tool ONE ticker at a time. Fetch in this order:\n"
        "1. S&P 500: ^GSPC\n"
        "2. Nasdaq Composite: ^IXIC\n"
        "3. Dow Jones: ^DJI\n"
        "4. FTSE 100 (UK): ^FTSE\n"
        "5. DAX (Germany): ^GDAXI\n"
        "6. Nikkei 225 (Japan): ^N225\n"
        "7. Hang Seng (Hong Kong): ^HSI\n\n"
        "IMPORTANT: Report ALL exact numbers. Do not skip any. Once you have all data, write your Final Answer."
    ),
    expected_output=(
        "A data table with exact 5-day % change, current price for: "
        "S&P 500, Nasdaq, Dow Jones, FTSE 100, DAX, Nikkei 225, Hang Seng. "
        "All numbers must be real Yahoo Finance data."
    ),
    agent=global_market_analyst,
    context=[task_news],
)


# ── Task 5: Worst-Hit Companies ───────────────────────────────────────────────
task_companies = Task(
    description=(
        "Identify and analyze the worst-hit stocks due to: {topic}. Do the following:\n"
        "1. Search DuckDuckGo for 'worst hit Indian stocks {topic}' and 'worst hit global stocks {topic}'\n"
        "2. Identify 3 Indian stocks and 3 international stocks that suffered the most\n"
        "3. Fetch exact 5-day data for each using Yahoo Finance (one ticker at a time)\n"
        "4. For each company explain in 2–3 sentences WHY {topic} specifically hurt them\n\n"
        "IMPORTANT: You MUST have real Yahoo Finance percentage data for each company. "
        "Once done, write your Final Answer immediately."
    ),
    expected_output=(
        "Two lists: (1) Top 3 worst-hit Indian stocks with exact % drop and business reason, "
        "(2) Top 3 worst-hit global stocks with exact % drop and business reason."
    ),
    agent=company_loss_analyst,
    context=[task_indian_mkts, task_global_mkts],
)


# ── Task 6: Data Verification ─────────────────────────────────────────────────
task_verify = Task(
    description=(
        "Verify a sample of the data collected by other agents about: {topic}. "
        "Pick any 4 tickers from the previous tasks and re-fetch them with Yahoo Finance. "
        "Compare the numbers — flag any that are missing, wrong, or suspicious. "
        "Confirm the data is real. IMPORTANT: After checking 4 tickers, output your Final Answer."
    ),
    expected_output=(
        "A verification summary: list of 4 tickers checked, their re-fetched values, "
        "and a VERIFIED / FLAGGED status for each. Note any discrepancies found."
    ),
    agent=data_verifier_analyst,
    context=[task_indian_mkts, task_global_mkts, task_companies],
)


# ── Task 7: Final Report ──────────────────────────────────────────────────────
task_report = Task(
    description=(
        f"Compile all research into a publication-quality Markdown report titled:\n"
        f"'# {{topic}} — Market Research Report ({datetime.now().strftime('%B %Y')})'\n\n"
        "Use ONLY the exact numbers provided by previous agents — do NOT invent any figures. "
        "REQUIRED structure:\n"
        "1. **Executive Summary** (150–200 words)\n"
        "2. **Geopolitical Context & Key Narratives** (from task_news)\n"
        "3. **Indian Market Impact** — include a Markdown table with all Indian indices + stocks\n"
        "   Columns: Index/Stock | Current Price | 5-Day Change % | 52-Week Range\n"
        "4. **Global Market Impact** — include a Markdown table with all global indices\n"
        "   Columns: Index | Market | Current Price | 5-Day Change %\n"
        "5. **Worst-Hit Companies** (Top 3 Indian + Top 3 Global with analysis)\n"
        "6. **Data Sources & Verification Notes**\n\n"
        "Use bold for key numbers. Minimum 1200 words. No placeholders. No made-up data."
    ),
    expected_output=(
        "A complete, data-dense Markdown report with real numbers in tables. "
        "Professional financial research quality. Minimum 1200 words."
    ),
    agent=financial_editor,
    context=[task_news, task_sources, task_indian_mkts, task_global_mkts, task_companies, task_verify],
    output_file=OUTPUT_FILE,
)
