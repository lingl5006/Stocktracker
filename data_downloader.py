"""
data_downloader.py (enhanced version)
=======================================
Downloads BOTH:
  1. 5-minute bars — last 60 days  (broad history)
  2. 1-minute bars — last 7 days   (recent high-resolution)

Uses 25 liquid NSE stocks across sectors for maximum signal diversity.
More stocks = more ORB breakout events = better model training.

Run:
    python3 data_downloader.py
"""

import asyncio
import asyncpg
import pandas as pd
import logging
import sys
from datetime import timezone, timedelta

DB_URI = "postgresql://postgres:quant_secret_pass@localhost:5432/alpha_tracker"

# 25 liquid NSE stocks across sectors — more diversity = better model
WATCHLIST = [
    # Banking & Finance
    {"token": 341249,  "symbol": "HDFCBANK.NS"},
    {"token": 1270529, "symbol": "ICICIBANK.NS"},
    {"token": 1510401, "symbol": "AXISBANK.NS"},
    {"token": 81153,   "symbol": "BAJFINANCE.NS"},
    {"token": 492033,  "symbol": "KOTAKBANK.NS"},
    {"token": 779521,  "symbol": "SBIN.NS"},
    # IT
    {"token": 408065,  "symbol": "INFY.NS"},
    {"token": 2953217, "symbol": "TCS.NS"},
    {"token": 969473,  "symbol": "WIPRO.NS"},
    {"token": 1850625, "symbol": "HCLTECH.NS"},
    {"token": 3465729, "symbol": "TECHM.NS"},
    # Energy & Infra
    {"token": 738561,  "symbol": "RELIANCE.NS"},
    {"token": 633601,  "symbol": "ONGC.NS"},
    {"token": 3834113, "symbol": "POWERGRID.NS"},
    {"token": 2977281, "symbol": "NTPC.NS"},
    # Auto
    {"token": 2815745, "symbol": "MARUTI.NS"},
    {"token": 519937,  "symbol": "M&M.NS"},
    {"token": 4267265, "symbol": "BAJAJ-AUTO.NS"},
    # Consumer & Pharma
    {"token": 356865,  "symbol": "HINDUNILVR.NS"},
    {"token": 424961,  "symbol": "ITC.NS"},
    {"token": 857857,  "symbol": "SUNPHARMA.NS"},
    {"token": 225537,  "symbol": "DRREDDY.NS"},
    # Metals & Others
    {"token": 895745,  "symbol": "TATASTEEL.NS"},
    {"token": 3001089, "symbol": "JSWSTEEL.NS"},
    {"token": 2952193, "symbol": "ULTRACEMCO.NS"},
]

IST = timezone(timedelta(hours=5, minutes=30))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout
)
logger = logging.getLogger("DataDownloader")


async def insert_bars(pool, token: int, df: pd.DataFrame, interval_label: str):
    if df.empty:
        return 0

    records = []
    for ts, row in df.iterrows():
        if hasattr(ts, 'tzinfo') and ts.tzinfo is not None:
            bar_time = ts.astimezone(timezone.utc)
        else:
            bar_time = ts.replace(tzinfo=timezone.utc)

        ist_time = bar_time.astimezone(IST)
        bar_hm = (ist_time.hour, ist_time.minute)
        if bar_hm < (9, 15) or bar_hm >= (15, 30):
            continue

        try:
            records.append((
                bar_time, token,
                float(row["Open"]), float(row["High"]),
                float(row["Low"]),  float(row["Close"]),
                int(row["Volume"]),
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
    try:
        import yfinance as yf
    except ImportError:
        logger.error("Run: pip install yfinance")
        return

    pool = await asyncpg.create_pool(DB_URI, min_size=2, max_size=5)
    total = 0
    failed = []

    # Download both intervals
    downloads = [
        ("5m",  "60d",  "5-min 60-day history"),
        ("1m",  "7d",   "1-min 7-day recent"),
    ]

    for interval, period, label in downloads:
        logger.info(f"\n{'═'*50}")
        logger.info(f"Downloading {label} for {len(WATCHLIST)} stocks...")
        logger.info(f"{'═'*50}")

        for instrument in WATCHLIST:
            token  = instrument["token"]
            symbol = instrument["symbol"]

            try:
                ticker = yf.Ticker(symbol)
                df     = ticker.history(period=period, interval=interval,
                                        auto_adjust=True)
                if df.empty:
                    logger.warning(f"  ⚠ {symbol}: no data")
                    failed.append(symbol)
                    continue

                n = await insert_bars(pool, token, df, interval)
                total += n
                logger.info(f"  ✅ {symbol}: {len(df)} bars → {n} inserted")

            except Exception as e:
                logger.error(f"  ❌ {symbol}: {e}")
                failed.append(symbol)

            await asyncio.sleep(0.5)

    await pool.close()

    logger.info(f"\n{'═'*50}")
    logger.info(f"Total bars inserted: {total:,}")
    if failed:
        logger.warning(f"Failed symbols: {list(set(failed))}")
        logger.info("These symbols may use different names on Yahoo Finance")
    logger.info("Ready to run: python3 feature_builder.py")
    logger.info(f"{'═'*50}")


if __name__ == "__main__":
    asyncio.run(main())
