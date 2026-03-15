"""
tools.py — Custom CrewAI tools for the dynamic market research pipeline.

CREWAI CONCEPT: Tools extend what agents can *do* beyond just thinking.
Each tool is a Python class that inherits BaseTool and implements _run().
Agents decide when to call a tool based on its name + description.
"""

import time
from crewai.tools import BaseTool


# ── Tool 1: DuckDuckGo Web Search ─────────────────────────────────────────────
class DuckDuckGoSearchTool(BaseTool):
    """
    Searches DuckDuckGo for news and articles — no API key needed.
    Used for gathering context, narratives, and qualitative information.
    """
    name: str        = "DuckDuckGo Web Search"
    description: str = (
        "Searches DuckDuckGo for the latest news and analysis on a topic. "
        "Input MUST be a plain text search string — NOT JSON, NOT a list, NOT a dictionary. "
        "Example correct input: Iran war stock market impact 2026. "
        "Example WRONG input: [{\"query\": \"Iran war\"}]. Just pass the search words directly."
    )

    def _run(self, query: str) -> str:
        import json as _json

        # Defensive input cleaning — handle cases where the model passes JSON or a list
        q = str(query).strip()
        if q.startswith("[") or q.startswith("{"):
            try:
                parsed = _json.loads(q)
                if isinstance(parsed, list) and len(parsed) > 0:
                    first = parsed[0]
                    q = first.get("query") or first.get("q") or str(first)
                elif isinstance(parsed, dict):
                    q = parsed.get("query") or parsed.get("q") or str(parsed)
            except Exception:
                pass  # Not valid JSON — use as-is

        q = q.strip().strip("\"'")

        try:
            from duckduckgo_search import DDGS
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(q, max_results=8):
                    results.append(
                        f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}\n"
                    )
            return "\n---\n".join(results) if results else "No results found."
        except Exception as e:
            return f"Search error: {str(e)}. Make sure duckduckgo-search is installed."



# ── Tool 2: Financial Source Discovery ────────────────────────────────────────
class SourceDiscoveryTool(BaseTool):
    """
    Searches for the best live financial data sources, analyst pages,
    and exchange reports for a specific market or index.
    """
    name: str        = "Financial Source Discovery"
    description: str = (
        "Finds the best live financial data sources, exchange reports, and analyst pages "
        "for a given market, index, or company. Input: market or company name "
        "(e.g., 'Nifty 50 India', 'FTSE 100 London', 'S&P 500 performance this week'). "
        "Returns URLs and descriptions of the best sources."
    )

    def _run(self, market: str) -> str:
        try:
            from duckduckgo_search import DDGS
            query = f"{market} stock market data live price today site:finance.yahoo.com OR site:nseindia.com OR site:moneycontrol.com OR site:reuters.com OR site:bloomberg.com OR site:investing.com"
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=6):
                    results.append(
                        f"Source: {r['title']}\nURL: {r['href']}\nDescription: {r['body']}\n"
                    )
            return "\n---\n".join(results) if results else "No sources found."
        except Exception as e:
            return f"Source discovery error: {str(e)}"


# ── Tool 3: Yahoo Finance Data Tool ──────────────────────────────────────────
class YahooFinanceTool(BaseTool):
    """
    Fetches real stock market data using yfinance.
    Includes 5-day price change, current price, 52-week range, and volume.
    Has automatic retry with exponential backoff for rate limit errors.
    """
    name: str        = "Yahoo Finance Stock Data"
    description: str = (
        "Fetches up to 5 days of real stock or index price data with percentage change. "
        "Input: EXACTLY ONE ticker symbol as a plain string. "
        "INDIAN STOCKS / INDICES: append '.NS' for NSE (e.g., 'RELIANCE.NS', 'TCS.NS', 'ADANIPORTS.NS'). "
        "     NSE indices: Nifty 50 = '^NSEI', Sensex = '^BSESN', Nifty Bank = '^NSEBANK'. "
        "     BSE stocks: append '.BO' (e.g., 'INFY.BO'). "
        "US INDICES: '^GSPC' (S&P500), '^IXIC' (Nasdaq), '^DJI' (Dow Jones). "
        "EUROPEAN: '^FTSE' (FTSE100), '^GDAXI' (DAX Germany), '^FCHI' (CAC40 France). "
        "ASIAN: '^N225' (Nikkei Japan), '^HSI' (Hang Seng HK), '^STI' (Straits Times Singapore). "
        "Do NOT pass lists, commas, or multiple symbols — call one at a time."
    )

    # Indian index names as they appear in the NSEIndia API
    NSE_INDEX_MAP: dict = {
        "^NSEI":    "NIFTY 50",
        "^BSESN":   "NIFTY 50",       # BSE Sensex — approximate with Nifty if BSE API not available
        "^NSEBANK": "NIFTY BANK",
        "^NSEIT":   "NIFTY IT",
        "^MSEI":    "NIFTY MIDCAP 100",
    }

    # stooq ticker mapping for global indices
    STOOQ_MAP: dict = {
        "^GSPC":  "^spx",    # S&P 500
        "^IXIC":  "^ndq",    # Nasdaq
        "^DJI":   "^dji",    # Dow Jones
        "^FTSE":  "^UKX",    # FTSE 100
        "^GDAXI": "^DAX",    # DAX Germany
        "^FCHI":  "^CAC",    # CAC40 France
        "^N225":  "^NKX",    # Nikkei 225
        "^HSI":   "^HSI",    # Hang Seng
        "^STI":   "^STI",    # Straits Times
    }

    def _run(self, ticker: str) -> str:
        # Clean up ticker
        ticker = ticker.strip().strip("[]\"'").split(",")[0].strip().upper()

        # 1. Indian indices → NSEIndia API (live, no rate limiting)
        if ticker in self.NSE_INDEX_MAP:
            result = self._fetch_nse_index(ticker)
            if result:
                return result

        # 2. Indian individual stocks (e.g. RELIANCE.NS) → NSEIndia stock API
        if ticker.endswith(".NS") or ticker.endswith(".BO"):
            result = self._fetch_nse_stock(ticker)
            if result:
                return result

        # 3. Global indices (^GSPC, ^DJI, ^N225, etc.) → stooq
        if ticker.startswith("^"):
            result = self._fetch_stooq(ticker)
            if result:
                return result

        # 4. Fallback: Yahoo Finance (US stocks, ETFs, etc.)
        return self._fetch_yfinance(ticker)

    def _fetch_nse_index(self, ticker: str) -> str:
        """Fetch live index data from NSEIndia public API — no rate limiting."""
        import requests
        nse_name = self.NSE_INDEX_MAP.get(ticker, "")
        try:
            session = requests.Session()
            session.headers.update({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Referer": "https://www.nseindia.com/"
            })
            session.get("https://www.nseindia.com", timeout=8)
            time.sleep(0.5)
            r = session.get("https://www.nseindia.com/api/allIndices", timeout=10)
            data = r.json()
            for item in data.get("data", []):
                if item.get("index") == nse_name:
                    last = item.get("last", "N/A")
                    chg  = item.get("change", "N/A")
                    pct  = item.get("percentChange", "N/A")
                    high = item.get("dayHigh", "N/A")
                    low  = item.get("dayLow", "N/A")
                    prev = item.get("previousClose", "N/A")
                    return (
                        f"━━━ {ticker} ({nse_name}) ━━━\n"
                        f"Source         : NSEIndia (live)\n"
                        f"Previous Close : {prev}\n"
                        f"Current Price  : {last}\n"
                        f"Day Change     : {chg} ({pct}%)\n"
                        f"Day High       : {high}\n"
                        f"Day Low        : {low}\n"
                    )
        except Exception as e:
            print(f"[NSE API] Failed for {ticker}: {e}")
        return ""

    def _fetch_nse_stock(self, ticker: str) -> str:
        """Fetch individual stock data from NSEIndia quote-equity API."""
        import requests
        # Strip .NS or .BO suffix for the API symbol
        symbol = ticker.replace(".NS", "").replace(".BO", "")
        try:
            session = requests.Session()
            session.headers.update({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Referer": "https://www.nseindia.com/"
            })
            session.get("https://www.nseindia.com", timeout=8)
            time.sleep(0.5)
            r = session.get(
                f"https://www.nseindia.com/api/quote-equity?symbol={symbol}",
                timeout=10
            )
            data = r.json()
            info = data.get("info", {})
            pd   = data.get("priceInfo", {})
            name = info.get("companyName", symbol)
            last = pd.get("lastPrice", "N/A")
            chg  = pd.get("change", "N/A")
            pct  = pd.get("pChange", "N/A")
            high = pd.get("intraDayHighLow", {}).get("max", "N/A")
            low  = pd.get("intraDayHighLow", {}).get("min", "N/A")
            w52h = pd.get("weekHighLow", {}).get("max", "N/A")
            w52l = pd.get("weekHighLow", {}).get("min", "N/A")
            prev = pd.get("previousClose", "N/A")
            return (
                f"━━━ {ticker} ({name}) ━━━\n"
                f"Source         : NSEIndia (live)\n"
                f"Previous Close : {prev}\n"
                f"Current Price  : {last}\n"
                f"Day Change     : {chg} ({pct}%)\n"
                f"Day High       : {high}\n"
                f"Day Low        : {low}\n"
                f"52-Week High   : {w52h}\n"
                f"52-Week Low    : {w52l}\n"
            )
        except Exception as e:
            print(f"[NSE Stock API] Failed for {ticker}: {e}")
        return ""

    def _fetch_stooq(self, ticker: str) -> str:
        """Fetch from stooq.com via pandas_datareader — no rate limiting."""
        try:
            import pandas_datareader.data as web
            from datetime import datetime, timedelta

            stooq_ticker = self.STOOQ_MAP.get(ticker, ticker.lower())
            end   = datetime.today()
            start = end - timedelta(days=10)  # Extra buffer for weekends/holidays

            time.sleep(1)  # Small courtesy delay
            df = web.DataReader(stooq_ticker, "stooq", start, end)

            if df is None or df.empty:
                return ""

            df = df.sort_index()  # stooq returns newest-first; sort ascending
            start_price = float(df["Close"].iloc[0])
            end_price   = float(df["Close"].iloc[-1])
            pct_change  = ((end_price - start_price) / start_price) * 100
            high_5d     = float(df["High"].max())
            low_5d      = float(df["Low"].min())
            vol         = int(df["Volume"].mean()) if "Volume" in df and df["Volume"].sum() > 0 else 0

            vol_str = f"{vol:,}" if vol > 0 else "N/A (index)"
            return (
                f"━━━ {ticker} ━━━\n"
                f"Source         : stooq.com\n"
                f"5-Day Open     : {start_price:.2f}\n"
                f"Latest Close   : {end_price:.2f}\n"
                f"5-Day Change   : {pct_change:+.2f}%\n"
                f"5-Day High     : {high_5d:.2f}\n"
                f"5-Day Low      : {low_5d:.2f}\n"
                f"Avg Daily Vol  : {vol_str}\n"
            )
        except Exception as e:
            print(f"[stooq] Failed for {ticker}: {e}")
            return ""

    def _fetch_yfinance(self, ticker: str) -> str:
        """Fallback to Yahoo Finance with exponential backoff."""
        import yfinance as yf
        import requests

        session = requests.Session()
        session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/123.0.0.0 Safari/537.36"
            )
        })

        wait_seconds = 10
        for attempt in range(1, 4):
            try:
                time.sleep(2)
                hist = yf.download(ticker, period="5d", auto_adjust=True,
                                   progress=False, session=session)
                if hist.empty:
                    stock = yf.Ticker(ticker, session=session)
                    hist = stock.history(period="5d")
                if hist.empty:
                    return f"No data found for ticker: {ticker}."

                if hasattr(hist.columns, "levels"):
                    hist.columns = hist.columns.droplevel(1)

                start_price = float(hist["Close"].iloc[0])
                end_price   = float(hist["Close"].iloc[-1])
                pct_change  = ((end_price - start_price) / start_price) * 100

                return (
                    f"━━━ {ticker} ━━━\n"
                    f"Source         : Yahoo Finance\n"
                    f"5-Day Open     : {start_price:.2f}\n"
                    f"Latest Close   : {end_price:.2f}\n"
                    f"5-Day Change   : {pct_change:+.2f}%\n"
                    f"5-Day High     : {float(hist['High'].max()):.2f}\n"
                    f"5-Day Low      : {float(hist['Low'].min()):.2f}\n"
                )
            except Exception as e:
                err = str(e)
                if "429" in err or "Rate" in err or "Too Many" in err:
                    if attempt < 3:
                        print(f"[YFinance] Rate limited for {ticker}. Waiting {wait_seconds}s...")
                        time.sleep(wait_seconds)
                        wait_seconds *= 2
                        continue
                    return f"Error: Rate limited for {ticker} after 3 retries."
                return f"Error fetching {ticker}: {err}"
        return f"Error: Could not fetch data for {ticker}."



# ── Exported tool instances ────────────────────────────────────────────────────
search_tool   = DuckDuckGoSearchTool()
source_tool   = SourceDiscoveryTool()
finance_tool  = YahooFinanceTool()

