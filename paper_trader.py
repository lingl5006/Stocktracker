"""
paper_trader.py
================
Real-time paper trading using today's actual NSE market data.

Fetches today's 1-minute bars from yfinance (15-min delayed)
and replays them through your pipeline in real market time —
one bar every 60 seconds, matching actual NSE session timing.

This means:
  - If you start at 10:00 AM, it replays from 9:15 AM up to now
    at fast speed to catch up, then switches to real-time (1 bar/min)
  - Signals fire on real price movements of real stocks
  - Dashboard shows live win/loss tracking
  - Accuracy tracker logs every outcome to PostgreSQL

All 25 stocks from your training watchlist are included.

Run alongside launcher.py:
    Terminal 1: python3 launcher.py
    Terminal 2: python3 dashboard_server.py
    Terminal 3: python3 paper_trader.py

Requirements:
    pip install yfinance
"""

import asyncio
import logging
import sys
from datetime import datetime, timezone, timedelta, date
from redis import asyncio as aioredis

# ── Config ────────────────────────────────────────────────────────────────────
REDIS_URL   = "redis://localhost:6379"
IST         = timezone(timedelta(hours=5, minutes=30))
SESSION_OPEN  = (9, 15)
SESSION_CLOSE = (15, 30)

# All 25 NSE stocks — Yahoo Finance symbols + instrument tokens
WATCHLIST = [
    {"token": 341249,  "symbol": "HDFCBANK.NS",    "name": "HDFCBANK"},
    {"token": 1270529, "symbol": "ICICIBANK.NS",   "name": "ICICIBANK"},
    {"token": 1510401, "symbol": "AXISBANK.NS",    "name": "AXISBANK"},
    {"token": 81153,   "symbol": "BAJFINANCE.NS",  "name": "BAJFINANCE"},
    {"token": 492033,  "symbol": "KOTAKBANK.NS",   "name": "KOTAKBANK"},
    {"token": 779521,  "symbol": "SBIN.NS",        "name": "SBIN"},
    {"token": 408065,  "symbol": "INFY.NS",        "name": "INFY"},
    {"token": 2953217, "symbol": "TCS.NS",         "name": "TCS"},
    {"token": 969473,  "symbol": "WIPRO.NS",       "name": "WIPRO"},
    {"token": 1850625, "symbol": "HCLTECH.NS",     "name": "HCLTECH"},
    {"token": 3465729, "symbol": "TECHM.NS",       "name": "TECHM"},
    {"token": 738561,  "symbol": "RELIANCE.NS",    "name": "RELIANCE"},
    {"token": 633601,  "symbol": "ONGC.NS",        "name": "ONGC"},
    {"token": 3834113, "symbol": "POWERGRID.NS",   "name": "POWERGRID"},
    {"token": 2977281, "symbol": "NTPC.NS",        "name": "NTPC"},
    {"token": 2815745, "symbol": "MARUTI.NS",      "name": "MARUTI"},
    {"token": 519937,  "symbol": "M&M.NS",         "name": "M&M"},
    {"token": 4267265, "symbol": "BAJAJ-AUTO.NS",  "name": "BAJAJ-AUTO"},
    {"token": 356865,  "symbol": "HINDUNILVR.NS",  "name": "HINDUNILVR"},
    {"token": 424961,  "symbol": "ITC.NS",         "name": "ITC"},
    {"token": 857857,  "symbol": "SUNPHARMA.NS",   "name": "SUNPHARMA"},
    {"token": 225537,  "symbol": "DRREDDY.NS",     "name": "DRREDDY"},
    {"token": 895745,  "symbol": "TATASTEEL.NS",   "name": "TATASTEEL"},
    {"token": 3001089, "symbol": "JSWSTEEL.NS",    "name": "JSWSTEEL"},
    {"token": 2952193, "symbol": "ULTRACEMCO.NS",  "name": "ULTRACEMCO"},
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout
)
logger = logging.getLogger("PaperTrader")


def is_market_open():
    """Check if NSE is currently open."""
    now_ist = datetime.now(IST)
    hm = (now_ist.hour, now_ist.minute)
    # Skip weekends
    if now_ist.weekday() >= 5:
        return False
    return SESSION_OPEN <= hm < SESSION_CLOSE


def fetch_todays_bars(symbol: str):
    """Fetch today's 1-minute bars from yfinance."""
    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol)
        df = ticker.history(period="1d", interval="1m", auto_adjust=True)
        if df.empty:
            return None
        return df
    except Exception as e:
        logger.error(f"Failed to fetch {symbol}: {e}")
        return None


async def inject_bar(redis, token: int, bar, bar_time_ist: datetime, name: str):
    """
    Inject a single 1-minute bar as a tick into stream:ticks.
    Sends 3 ticks per bar to simulate intra-bar price movement:
      tick 1 → open price (bar start)
      tick 2 → high or low (mid-bar movement)
      tick 3 → close price (bar end, triggers aggregator flush)
    """
    o = float(bar["Open"])
    h = float(bar["High"])
    l = float(bar["Low"])
    c = float(bar["Close"])
    v = int(bar["Volume"])

    # Convert bar time to UTC ISO string for aggregator
    bar_ts = bar_time_ist.astimezone(timezone.utc).isoformat()

    # Tick 1 — open
    await redis.xadd("stream:ticks", {
        "token": str(token), "ltp": str(o),
        "volume": str(v // 3), "timestamp": bar_ts
    }, approximate=True, maxlen=200000)

    # Tick 2 — mid-bar (high if bullish bar, low if bearish)
    mid_price = h if c >= o else l
    mid_ts = (bar_time_ist + timedelta(seconds=30)).astimezone(timezone.utc).isoformat()
    await redis.xadd("stream:ticks", {
        "token": str(token), "ltp": str(mid_price),
        "volume": str(v // 3 * 2), "timestamp": mid_ts
    }, approximate=True, maxlen=200000)

    # Tick 3 — close (next-minute timestamp triggers bar flush)
    flush_ts = (bar_time_ist + timedelta(minutes=1, seconds=3)).astimezone(timezone.utc).isoformat()
    await redis.xadd("stream:ticks", {
        "token": str(token), "ltp": str(c),
        "volume": str(v), "timestamp": flush_ts
    }, approximate=True, maxlen=200000)


async def main():
    try:
        import yfinance as yf
    except ImportError:
        logger.error("Run: pip install yfinance")
        return

    # ── Check market is open ──────────────────────────────────────────────────
    now_ist  = datetime.now(IST)
    today    = now_ist.date()

    if now_ist.weekday() >= 5:
        logger.error(f"Today is {now_ist.strftime('%A')} — NSE is closed on weekends.")
        logger.info("Paper trading only works on weekdays (Mon–Fri).")
        return

    logger.info(f"\n{'═'*56}")
    logger.info(f"  NSE PAPER TRADER — {today.strftime('%d %b %Y')} ({now_ist.strftime('%A')})")
    logger.info(f"  Stocks: {len(WATCHLIST)} | Mode: Real-time replay")
    logger.info(f"{'═'*56}\n")

    # ── Connect to Redis ──────────────────────────────────────────────────────
    redis = await aioredis.from_url(REDIS_URL, decode_responses=True)

    # ── Download today's data for all stocks ──────────────────────────────────
    logger.info("Downloading today's market data from Yahoo Finance...")
    stock_data = {}

    for instrument in WATCHLIST:
        symbol = instrument["symbol"]
        name   = instrument["name"]
        df = fetch_todays_bars(symbol)
        if df is not None and not df.empty:
            # Filter to NSE session hours only
            session_bars = []
            for ts, row in df.iterrows():
                if hasattr(ts, 'tzinfo') and ts.tzinfo is not None:
                    ist_time = ts.astimezone(IST)
                else:
                    ist_time = ts.replace(tzinfo=timezone.utc).astimezone(IST)
                hm = (ist_time.hour, ist_time.minute)
                if SESSION_OPEN <= hm < SESSION_CLOSE:
                    session_bars.append((ist_time, row))

            if session_bars:
                stock_data[instrument["token"]] = {
                    "name":  name,
                    "bars":  session_bars,
                }
                logger.info(f"  ✅ {name:15s}: {len(session_bars)} bars downloaded")
            else:
                logger.warning(f"  ⚠  {name:15s}: no session bars found")
        else:
            logger.warning(f"  ❌ {name:15s}: no data from Yahoo Finance")

        await asyncio.sleep(0.3)

    if not stock_data:
        logger.error("No data downloaded. Market may not have opened yet or it's a holiday.")
        await redis.aclose()
        return

    logger.info(f"\n  {len(stock_data)} stocks loaded. Starting replay...\n")

    # ── Build unified timeline ────────────────────────────────────────────────
    # Collect all (bar_time, token) pairs sorted chronologically
    # This lets us replay all stocks in correct time order
    timeline = []
    for token, data in stock_data.items():
        for bar_time_ist, row in data["bars"]:
            timeline.append((bar_time_ist, token, data["name"], row))
    timeline.sort(key=lambda x: x[0])

    if not timeline:
        logger.error("No bars in timeline.")
        await redis.aclose()
        return

    # ── Split into catchup (past bars) and live (future bars) ────────────────
    now_ist     = datetime.now(IST)
    past_bars   = [(t, tok, n, r) for t, tok, n, r in timeline if t <= now_ist]
    future_bars = [(t, tok, n, r) for t, tok, n, r in timeline if t >  now_ist]

    logger.info(f"{'─'*56}")
    logger.info(f"  Bars to catch up (past)  : {len(past_bars):,}")
    logger.info(f"  Bars to replay (live)    : {len(future_bars):,}")
    logger.info(f"{'─'*56}\n")

    # ── Phase 1: Catch-up replay (fast, 0.1s per bar) ─────────────────────────
    if past_bars:
        logger.info(f"⏩ CATCH-UP MODE — replaying {len(past_bars)} past bars fast...")
        bar_count = 0
        for bar_time_ist, token, name, row in past_bars:
            await inject_bar(redis, token, row, bar_time_ist, name)
            bar_count += 1
            if bar_count % 100 == 0:
                pct = bar_count / len(past_bars) * 100
                logger.info(f"   Catch-up: {bar_count}/{len(past_bars)} bars ({pct:.0f}%)")
            await asyncio.sleep(0.05)   # fast replay

        logger.info(f"✅ Catch-up complete. Now switching to real-time mode.\n")

    # ── Phase 2: Real-time replay (60s per bar group) ─────────────────────────
    if not future_bars:
        logger.info("No future bars to replay — market may have closed.")
        logger.info("Run again tomorrow during market hours (9:15–15:30 IST).")
        await redis.aclose()
        return

    logger.info(f"🕐 REAL-TIME MODE — {len(future_bars)} bars remaining")
    logger.info(f"   Next bar at: {future_bars[0][0].strftime('%H:%M IST')}")
    logger.info(f"   Session ends: 15:30 IST\n")

    # Group future bars by minute — inject all stocks for a given minute together
    minute_groups: dict = {}
    for bar_time_ist, token, name, row in future_bars:
        minute_key = bar_time_ist.replace(second=0, microsecond=0)
        if minute_key not in minute_groups:
            minute_groups[minute_key] = []
        minute_groups[minute_key].append((token, name, row))

    for minute_time in sorted(minute_groups.keys()):
        # Wait until this minute arrives in real time
        now_ist   = datetime.now(IST)
        wait_secs = (minute_time - now_ist).total_seconds()

        if wait_secs > 0:
            logger.info(
                f"⏳ Waiting {wait_secs:.0f}s for {minute_time.strftime('%H:%M IST')} "
                f"({len(minute_groups[minute_time])} stocks)..."
            )
            await asyncio.sleep(wait_secs)

        # Inject all stocks for this minute
        bars_this_minute = minute_groups[minute_time]
        for token, name, row in bars_this_minute:
            await inject_bar(redis, token, row, minute_time, name)

        # Log a summary for this minute
        closes = [float(r["Close"]) for _, _, r in bars_this_minute]
        logger.info(
            f"📊 {minute_time.strftime('%H:%M IST')} — "
            f"injected {len(bars_this_minute)} stocks | "
            f"price range: ₹{min(closes):,.1f}–₹{max(closes):,.1f}"
        )

        # Check if session is over
        now_ist = datetime.now(IST)
        if (now_ist.hour, now_ist.minute) >= SESSION_CLOSE:
            logger.info("\n🔔 15:30 IST — NSE session closed.")
            break

    logger.info(f"\n{'═'*56}")
    logger.info(f"  Paper trading session complete.")
    logger.info(f"  Check dashboard at http://localhost:8080")
    logger.info(f"{'═'*56}\n")

    await redis.aclose()


if __name__ == "__main__":
    asyncio.run(main())
