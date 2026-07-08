"""
data_downloader_kite.py
========================
Downloads 2 years of 1-minute OHLCV bars for 25 NSE stocks
using the Zerodha Kite Historical API (Connect plan).

Kite API limits:
  - 1-minute data: max 60 days per request
  - Rate limit: 3 requests/second
  - So we chunk 2 years into 60-day windows and loop

Total estimated bars: ~25 stocks × 500 trading days × 375 bars/day
                    = ~4,687,500 bars (~2-3 hours to download)

Run:
    python3 data_downloader_kite.py

Requirements:
    pip install kiteconnect asyncpg
"""

import asyncio
import asyncpg
import logging
import sys
import os
import time
from datetime import datetime, timedelta, timezone, date
from kiteconnect import KiteConnect

# ── Load credentials from ~/.quant_env ───────────────────────────────────────
ENV_FILE = os.path.expanduser("~/.quant_env")

def load_env():
    creds = {}
    with open(ENV_FILE) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                creds[k.strip()] = v.strip()
    return creds

creds        = load_env()
API_KEY      = creds["KITE_API_KEY"]
ACCESS_TOKEN = creds["KITE_ACCESS_TOKEN"]

DB_URI       = "postgresql://postgres:quant_secret_pass@localhost:5432/alpha_tracker"

# ── NSE Watchlist ─────────────────────────────────────────────────────────────
# Instrument tokens from Kite — verified NSE tokens
WATCHLIST = [
    {"token": 341249,  "symbol": "HDFCBANK",    "exchange": "NSE"},
    {"token": 1270529, "symbol": "ICICIBANK",   "exchange": "NSE"},
    {"token": 1510401, "symbol": "AXISBANK",    "exchange": "NSE"},
    {"token": 81153,   "symbol": "BAJFINANCE",  "exchange": "NSE"},
    {"token": 492033,  "symbol": "KOTAKBANK",   "exchange": "NSE"},
    {"token": 779521,  "symbol": "SBIN",        "exchange": "NSE"},
    {"token": 408065,  "symbol": "INFY",        "exchange": "NSE"},
    {"token": 2953217, "symbol": "TCS",         "exchange": "NSE"},
    {"token": 969473,  "symbol": "WIPRO",       "exchange": "NSE"},
    {"token": 1850625, "symbol": "HCLTECH",     "exchange": "NSE"},
    {"token": 3465729, "symbol": "TECHM",       "exchange": "NSE"},
    {"token": 738561,  "symbol": "RELIANCE",    "exchange": "NSE"},
    {"token": 633601,  "symbol": "ONGC",        "exchange": "NSE"},
    {"token": 3834113, "symbol": "POWERGRID",   "exchange": "NSE"},
    {"token": 2977281, "symbol": "NTPC",        "exchange": "NSE"},
    {"token": 2815745, "symbol": "MARUTI",      "exchange": "NSE"},
    {"token": 519937,  "symbol": "M&M",         "exchange": "NSE"},
    {"token": 4267265, "symbol": "BAJAJ-AUTO",  "exchange": "NSE"},
    {"token": 356865,  "symbol": "HINDUNILVR",  "exchange": "NSE"},
    {"token": 424961,  "symbol": "ITC",         "exchange": "NSE"},
    {"token": 857857,  "symbol": "SUNPHARMA",   "exchange": "NSE"},
    {"token": 225537,  "symbol": "DRREDDY",     "exchange": "NSE"},
    {"token": 895745,  "symbol": "TATASTEEL",   "exchange": "NSE"},
    {"token": 3001089, "symbol": "JSWSTEEL",    "exchange": "NSE"},
    {"token": 2952193, "symbol": "ULTRACEMCO",  "exchange": "NSE"},
]

# ── Date range ────────────────────────────────────────────────────────────────
END_DATE   = date.today()
START_DATE = END_DATE - timedelta(days=730)   # 2 years
CHUNK_DAYS = 60                                # Kite 1-min limit per request

# ── Rate limiting ─────────────────────────────────────────────────────────────
REQUESTS_PER_SEC = 3
DELAY_BETWEEN_REQUESTS = 1.0 / REQUESTS_PER_SEC   # 0.33s

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout
)
logger = logging.getLogger("KiteDownloader")


def date_chunks(start: date, end: date, chunk: int):
    """Yield (from_date, to_date) in chunk-day windows."""
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + timedelta(days=chunk), end)
        yield cursor, chunk_end
        cursor = chunk_end + timedelta(days=1)


async def insert_bars(pool: asyncpg.Pool, token: int, bars: list, symbol: str) -> int:
    """Bulk insert bars into TimescaleDB."""
    if not bars:
        return 0

    IST = timezone(timedelta(hours=5, minutes=30))
    records = []

    for bar in bars:
        bar_time = bar["date"]
        if isinstance(bar_time, datetime):
            if bar_time.tzinfo is None:
                bar_time = bar_time.replace(tzinfo=IST)
            bar_time = bar_time.astimezone(timezone.utc)
        else:
            continue

        # Only keep bars within NSE session (9:15–15:30 IST)
        ist_time = bar_time.astimezone(IST)
        hm = (ist_time.hour, ist_time.minute)
        if hm < (9, 15) or hm >= (15, 30):
            continue

        try:
            records.append((
                bar_time,
                token,
                float(bar["open"]),
                float(bar["high"]),
                float(bar["low"]),
                float(bar["close"]),
                int(bar["volume"]),
            ))
        except Exception:
            continue

    if not records:
        return 0

    async with pool.acquire() as conn:
        await conn.executemany(
            """
            INSERT INTO stock_bars_1m
                (time, instrument_token, open, high, low, close, volume)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            ON CONFLICT (instrument_token, time) DO NOTHING
            """,
            records,
        )

    return len(records)


async def main():
    kite = KiteConnect(api_key=API_KEY)
    kite.set_access_token(ACCESS_TOKEN)

    try:
        profile = kite.profile()
        logger.info(f"Connected as: {profile['user_name']} ({profile['user_id']})")
    except Exception as e:
        logger.error(f"Kite connection failed: {e}")
        logger.error("Run python3 generate_token.py to refresh your access token")
        return

    pool = await asyncpg.create_pool(DB_URI, min_size=2, max_size=10)

    logger.info(f"\n{'═'*60}")
    logger.info(f"  Kite 1-Minute Historical Data Downloader")
    logger.info(f"  Stocks    : {len(WATCHLIST)}")
    logger.info(f"  Date range: {START_DATE} → {END_DATE}")
    logger.info(f"  Est. bars : ~{len(WATCHLIST) * 500 * 375:,}")
    logger.info(f"  Est. time : 2-3 hours (Kite rate limit)")
    logger.info(f"{'═'*60}\n")

    total_bars  = 0
    failed      = []

    for idx, instrument in enumerate(WATCHLIST, 1):
        token  = instrument["token"]
        symbol = instrument["symbol"]
        instrument_bars = 0
        chunk_count     = 0
        chunks          = list(date_chunks(START_DATE, END_DATE, CHUNK_DAYS))

        logger.info(f"[{idx:2d}/{len(WATCHLIST)}] {symbol:15s} — {len(chunks)} chunks to download")

        for chunk_start, chunk_end in chunks:
            chunk_count += 1
            try:
                bars = kite.historical_data(
                    instrument_token = token,
                    from_date        = chunk_start.strftime("%Y-%m-%d %H:%M:%S"),
                    to_date          = chunk_end.strftime("%Y-%m-%d %H:%M:%S"),
                    interval         = "minute",
                    continuous       = False,
                    oi               = False,
                )

                n = await insert_bars(pool, token, bars, symbol)
                instrument_bars += n

                if chunk_count % 5 == 0 or chunk_count == len(chunks):
                    pct = chunk_count / len(chunks) * 100
                    logger.info(
                        f"  {symbol} {pct:5.1f}% | "
                        f"chunk {chunk_count}/{len(chunks)} | "
                        f"{chunk_start}→{chunk_end} | "
                        f"{len(bars)} bars fetched | "
                        f"{instrument_bars:,} total inserted"
                    )

                time.sleep(DELAY_BETWEEN_REQUESTS)

            except Exception as e:
                logger.error(f"  {symbol} chunk {chunk_start}→{chunk_end} failed: {e}")
                time.sleep(2.0)
                failed.append(f"{symbol} {chunk_start}→{chunk_end}")

        total_bars += instrument_bars
        logger.info(f"  ✅ {symbol} complete — {instrument_bars:,} bars inserted\n")

    await pool.close()

    logger.info(f"\n{'═'*60}")
    logger.info(f"  DOWNLOAD COMPLETE")
    logger.info(f"  Total bars inserted : {total_bars:,}")
    logger.info(f"  Failed chunks       : {len(failed)}")
    if failed:
        logger.warning(f"  Failed: {failed[:10]}")
    logger.info(f"{'═'*60}\n")


if __name__ == "__main__":
    asyncio.run(main())
