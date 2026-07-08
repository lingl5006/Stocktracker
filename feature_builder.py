"""
feature_builder.py (v4 — corrected)
=====================================
Bugs fixed from v4 review:
  - Bug 1: Look-ahead bias — session_date filter restored in label_signals
  - Bug 2: ORB logic now matches feature_worker.py (lock first, then update)
  - Bug 3: First session prev_day values set to NaN (not 0.0 sentinel)
  - Added: pdh_distance_atr (how far above/below PDH in ATR units)
  - Added: gap_type (categorical: -2, -1, 0, 1, 2)
"""

import asyncio
import asyncpg
import pandas as pd
import numpy as np
import logging
import sys
import os
from datetime import timezone, timedelta

DB_URI       = "postgresql://postgres:quant_secret_pass@localhost:5432/alpha_tracker"
OUTPUT_CSV   = "training_data.csv"
IST          = timezone(timedelta(hours=5, minutes=30))

SESSION_OPEN  = (9, 15)
ORB_END       = (9, 30)
SESSION_CLOSE = (15, 30)

# Asymmetric labels — only clear winners get label=1
TARGET_PCT   = 0.010   # 1.0% target
STOP_PCT     = 0.005   # 0.5% stop
FORWARD_BARS = 20      # 20 bars look-ahead

FEATURE_COLS = [
    # Core indicators
    "close_over_vwap", "close_over_orb_h", "close_over_orb_l",
    "volume_intensity", "rsi_norm", "macd_line", "macd_histogram",
    "atr", "supertrend_dir",
    # Breakout quality
    "breakout_strength", "vwap_distance", "orb_range",
    # Time of day
    "minutes_since_open",
    # Gap features
    "gap_pct", "gap_type",
    # Previous day levels
    "close_over_pdh", "pdh_cleared", "pdh_distance_atr",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout
)
logger = logging.getLogger("FeatureBuilder")


# ── Indicator computation ─────────────────────────────────────────────────────

def compute_session_features(
    bars_df: pd.DataFrame,
    prev_day_high: float,
    prev_day_low: float,
    prev_day_close: float,
    is_first_session: bool,
) -> pd.DataFrame:
    bars_df = bars_df.sort_values("time").reset_index(drop=True)
    rows = []

    cum_tp_vol = cum_vol = 0.0
    orb_high = orb_low = np.nan
    orb_locked = False
    vol_sum = vol_count = 0
    prev_close = atr_val = None
    ema_fast = ema_slow = ema_signal = None
    st_atr = st_upper = st_lower = None
    st_dir = 1
    closes = []
    rsi_avg_gain = rsi_avg_loss = 0.0
    rsi_seeded = False

    RSI_P = 14; MACD_F = 12; MACD_S = 26; MACD_SIG = 9
    ATR_P = 14; ST_ATR = 10; ST_MULT = 3.0

    # ── Gap calculation ───────────────────────────────────────────────────────
    # Bug 3 fix: if first session, no previous day → use NaN, not 0.0
    # These will be dropped by model_trainer's dropna(subset=FEATURE_COLS)
    if is_first_session or prev_day_close <= 0:
        gap_pct  = np.nan
        gap_type = np.nan
    else:
        today_open = float(bars_df.iloc[0]["open"]) if len(bars_df) > 0 else prev_day_close
        gap_pct_val = (today_open - prev_day_close) / prev_day_close * 100

        # Categorical gap type: -2=strong down, -1=mild down, 0=flat, 1=mild up, 2=strong up
        if   gap_pct_val >=  1.0: gap_type =  2
        elif gap_pct_val >=  0.25: gap_type =  1
        elif gap_pct_val <= -1.0: gap_type = -2
        elif gap_pct_val <= -0.25: gap_type = -1
        else:                      gap_type =  0

        gap_pct = round(gap_pct_val, 4)

    for _, bar in bars_df.iterrows():
        h   = float(bar.high)
        l   = float(bar.low)
        c   = float(bar.close)
        o   = float(bar.open)
        vol = int(bar.volume)
        bar_ist = bar.time.astimezone(IST)
        bar_hm  = (bar_ist.hour, bar_ist.minute)

        if bar_hm < SESSION_OPEN or bar_hm >= SESSION_CLOSE:
            continue

        # Minutes since open
        minutes_since_open = (bar_ist.hour - 9) * 60 + (bar_ist.minute - 15)

        # VWAP
        tp = (h + l + c) / 3
        cum_tp_vol += tp * vol
        cum_vol    += vol
        vwap = cum_tp_vol / cum_vol if cum_vol > 0 else c

        # ── ORB — Bug 2 fix ───────────────────────────────────────────────────
        # Lock FIRST, then update — matches feature_worker.py exactly
        # 9:30 bar is NOT included in ORB (consistent with live pipeline)
        if bar_hm >= ORB_END:
            orb_locked = True

        if not orb_locked:
            orb_high = h if np.isnan(orb_high) else max(orb_high, h)
            orb_low  = l if np.isnan(orb_low)  else min(orb_low,  l)

        # Volume intensity
        vol_sum   += vol
        vol_count += 1
        avg_vol    = vol_sum / vol_count
        vol_intensity = vol / avg_vol if avg_vol > 0 else 0.0

        # ATR (Wilder)
        tr = (h - l) if prev_close is None else max(
            h - l, abs(h - prev_close), abs(l - prev_close)
        )
        atr_val    = tr if atr_val is None else ((ATR_P - 1) * atr_val + tr) / ATR_P
        prev_close = c

        # RSI (Wilder)
        closes.append(c)
        rsi = 50.0
        if len(closes) >= 2:
            delta = closes[-1] - closes[-2]
            gain  = max(delta,  0.0)
            loss  = max(-delta, 0.0)
            if not rsi_seeded and len(closes) >= RSI_P + 1:
                g  = [max(closes[i] - closes[i-1], 0) for i in range(1, RSI_P + 1)]
                ls = [max(closes[i-1] - closes[i], 0) for i in range(1, RSI_P + 1)]
                rsi_avg_gain = np.mean(g)
                rsi_avg_loss = np.mean(ls)
                rsi_seeded   = True
            if rsi_seeded:
                rsi_avg_gain = ((RSI_P - 1) * rsi_avg_gain + gain) / RSI_P
                rsi_avg_loss = ((RSI_P - 1) * rsi_avg_loss + loss) / RSI_P
                rsi = 100.0 if rsi_avg_loss == 0 else 100 - (100 / (1 + rsi_avg_gain / rsi_avg_loss))

        # MACD
        kf = 2 / (MACD_F + 1);   ks = 2 / (MACD_S + 1);   kg = 2 / (MACD_SIG + 1)
        ema_fast   = c if ema_fast   is None else c * kf + ema_fast   * (1 - kf)
        ema_slow   = c if ema_slow   is None else c * ks + ema_slow   * (1 - ks)
        macd_line  = ema_fast - ema_slow
        ema_signal = macd_line if ema_signal is None else macd_line * kg + ema_signal * (1 - kg)
        macd_hist  = macd_line - ema_signal

        # Supertrend
        st_tr = (h - l) if len(closes) < 2 else max(
            h - l, abs(h - closes[-2]), abs(l - closes[-2])
        )
        st_atr = st_tr if st_atr is None else ((ST_ATR - 1) * st_atr + st_tr) / ST_ATR
        mid    = (h + l) / 2
        b_up   = mid + ST_MULT * st_atr
        b_lo   = mid - ST_MULT * st_atr
        pu, pl = st_upper, st_lower
        if pu is None:
            st_upper = b_up;  st_lower = b_lo
        else:
            st_upper = min(b_up, pu) if len(closes) >= 2 and closes[-2] > pu else b_up
            st_lower = max(b_lo, pl) if len(closes) >= 2 and closes[-2] < pl else b_lo
            if   c > pu: st_dir =  1
            elif c < pl: st_dir = -1

        # ── Derived ratios ────────────────────────────────────────────────────
        close_over_vwap  = round(c / vwap, 6)     if vwap > 0                          else 1.0
        close_over_orb_h = round(c / orb_high, 6) if not np.isnan(orb_high) and orb_high > 0 else np.nan
        close_over_orb_l = round(c / orb_low,  6) if not np.isnan(orb_low)  and orb_low  > 0 else np.nan

        # Breakout strength (ATR units above ORB high)
        if not np.isnan(orb_high) and atr_val and atr_val > 0:
            breakout_strength = round((c - orb_high) / atr_val, 4)
        else:
            breakout_strength = 0.0

        # VWAP distance %
        vwap_distance = round((c - vwap) / vwap * 100, 4) if vwap > 0 else 0.0

        # ORB range (volatility of the opening range)
        if not np.isnan(orb_high) and not np.isnan(orb_low) and orb_low > 0:
            orb_range = round((orb_high - orb_low) / orb_low * 100, 4)
        else:
            orb_range = np.nan

        # ── Previous day level features ───────────────────────────────────────
        # Bug 3 fix: first session has no prev day → use NaN (dropped by dropna)
        if is_first_session or prev_day_high <= 0:
            close_over_pdh   = np.nan
            pdh_cleared      = np.nan
            pdh_distance_atr = np.nan
        else:
            close_over_pdh   = round(c / prev_day_high, 6)
            pdh_cleared      = 1 if c > prev_day_high else 0
            pdh_distance_atr = round((c - prev_day_high) / atr_val, 4) if atr_val and atr_val > 0 else 0.0

        rows.append({
            # Raw OHLCV
            "time":               bar.time,
            "instrument_token":   bar.instrument_token,
            "session_date":       bar_ist.date(),       # Bug 1 fix: restored for label_signals
            "open":  o, "high": h, "low": l, "close": c, "volume": vol,
            # Computed indicators
            "vwap":               round(vwap, 4),
            "orb_high":           round(orb_high, 2) if not np.isnan(orb_high) else np.nan,
            "orb_low":            round(orb_low,  2) if not np.isnan(orb_low)  else np.nan,
            "orb_locked":         orb_locked,
            "volume_intensity":   round(vol_intensity, 4),
            "rsi":                round(rsi, 2),
            "macd_line":          round(macd_line, 4),
            "macd_histogram":     round(macd_hist, 4),
            "atr":                round(atr_val, 4),
            "supertrend_dir":     st_dir,
            # Feature columns
            "close_over_vwap":    close_over_vwap,
            "close_over_orb_h":   close_over_orb_h,
            "close_over_orb_l":   close_over_orb_l,
            "rsi_norm":           round((rsi - 50) / 50, 4),
            "breakout_strength":  breakout_strength,
            "vwap_distance":      vwap_distance,
            "orb_range":          orb_range,
            "minutes_since_open": minutes_since_open,
            "gap_pct":            gap_pct,
            "gap_type":           gap_type,
            "close_over_pdh":     close_over_pdh,
            "pdh_cleared":        pdh_cleared,
            "pdh_distance_atr":   pdh_distance_atr,
        })

    return pd.DataFrame(rows)


# ── Labelling ─────────────────────────────────────────────────────────────────

def label_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Labels each bar where a signal would fire.
    Bug 1 fix: session_date filter restored — prevents look-ahead
    bias where a late-day signal looks forward into the next session.
    """
    df = df.copy().reset_index(drop=True)

    signal_mask = (
        (df["orb_locked"]           == True)    &
        (df["close_over_orb_h"].notna())         &
        (df["close"]                >  df["orb_high"]) &
        (df["close"]                >  df["vwap"])     &
        (df["volume_intensity"]     >  1.5)      &
        (df["rsi"]                  >  45)       &
        (df["rsi"]                  <  75)
    )

    signal_indices = df.index[signal_mask].tolist()
    labels = {}

    for i in signal_indices:
        row   = df.loc[i]
        entry = row["close"]
        token = row["instrument_token"]

        target_price = entry * (1 + TARGET_PCT)
        stop_price   = entry * (1 - STOP_PCT)
        result       = 0   # default: loss

        # Bug 1 fix: filter future bars to same instrument AND same session date
        # Prevents signals near end-of-day from using next day's prices
        future = df.loc[i + 1 : i + FORWARD_BARS]
        future = future[
            (future["instrument_token"] == token) &
            (future["session_date"]     == row["session_date"])
        ]

        for _, fbar in future.iterrows():
            if fbar["high"] >= target_price:
                result = 1; break
            if fbar["low"]  <= stop_price:
                result = 0; break

        # Neither hit within session — stricter: mark as loss
        # Only clear winners (target hit) get label=1
        labels[i] = result

    df["label"] = np.nan
    for idx, lbl in labels.items():
        df.at[idx, "label"] = lbl

    return df


# ── Main ──────────────────────────────────────────────────────────────────────

async def main():
    pool = await asyncpg.create_pool(DB_URI, min_size=1, max_size=3)

    async with pool.acquire() as conn:
        token_rows = await conn.fetch(
            "SELECT DISTINCT instrument_token FROM stock_bars_1m ORDER BY instrument_token"
        )

    tokens = [r["instrument_token"] for r in token_rows]
    logger.info(f"Found {len(tokens)} tokens. Processing one at a time to save RAM...")

    if os.path.exists(OUTPUT_CSV):
        os.remove(OUTPUT_CSV)

    total_signals = 0
    total_winners = 0
    first_write   = True
    skipped       = 0

    for idx, token in enumerate(tokens, 1):
        logger.info(f"\n[{idx}/{len(tokens)}] Processing token={token}...")

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT time, instrument_token, open, high, low, close, volume
                FROM stock_bars_1m
                WHERE instrument_token = $1
                ORDER BY time
                """,
                token
            )

        if not rows:
            logger.warning(f"  No bars for token={token}")
            continue

        df = pd.DataFrame([dict(r) for r in rows])
        if df["time"].dt.tz is None:
            df["time"] = df["time"].dt.tz_localize("UTC")

        df["session_date"] = df["time"].dt.tz_convert(IST).dt.date
        dates = sorted(df["session_date"].unique())
        logger.info(f"  {len(df):,} bars | {len(dates)} sessions | "
                    f"{df['time'].min().date()} → {df['time'].max().date()}")

        # Skip tokens with too few sessions — statistically unreliable
        if len(dates) < 50:
            logger.info(f"  Skipping — only {len(dates)} sessions (need 50+)")
            skipped += 1
            del df
            continue

        all_sessions = []

        for i, session_date in enumerate(dates):
            session_df = df[df["session_date"] == session_date].copy()

            # Get previous day OHLC for gap + PDH features
            if i > 0:
                prev_date  = dates[i - 1]
                prev_df    = df[df["session_date"] == prev_date]
                prev_high  = float(prev_df["high"].max())       if len(prev_df) > 0 else 0.0
                prev_low   = float(prev_df["low"].min())        if len(prev_df) > 0 else 0.0
                prev_close = float(prev_df["close"].iloc[-1])   if len(prev_df) > 0 else 0.0
                is_first   = False
            else:
                # Bug 3 fix: mark as first session → NaN features, not 0.0 sentinel
                prev_high = prev_low = prev_close = 0.0
                is_first  = True

            features_df = compute_session_features(
                session_df, prev_high, prev_low, prev_close, is_first
            )
            if len(features_df) > 0:
                all_sessions.append(features_df)

        del df

        if not all_sessions:
            continue

        token_df    = pd.concat(all_sessions, ignore_index=True)
        del all_sessions

        labelled_df = label_signals(token_df)
        del token_df

        signal_df = labelled_df.dropna(subset=["label"])
        signal_df = signal_df[signal_df["label"].isin([0, 1])].copy()
        del labelled_df

        if len(signal_df) == 0:
            logger.info(f"  No signals for token={token}")
            continue

        wins = int(signal_df["label"].sum())
        logger.info(f"  Signals: {len(signal_df):,} | "
                    f"Winners: {wins} ({wins/len(signal_df):.1%})")

        total_signals += len(signal_df)
        total_winners += wins

        # Save incrementally — avoids loading all data into RAM at once
        out = signal_df[FEATURE_COLS + ["label", "time", "instrument_token"]].copy()
        out.to_csv(
            OUTPUT_CSV,
            mode="w" if first_write else "a",
            header=first_write,
            index=False
        )
        first_write = False
        del signal_df, out

    await pool.close()

    logger.info(f"\n{'═'*56}")
    logger.info(f"✅ Training data saved: {OUTPUT_CSV}")
    logger.info(f"   Tokens processed : {len(tokens) - skipped}")
    logger.info(f"   Tokens skipped   : {skipped} (< 50 sessions)")
    logger.info(f"   Total signals    : {total_signals:,}")
    logger.info(f"   Total winners    : {total_winners:,}")
    if total_signals > 0:
        logger.info(f"   Overall win %    : {total_winners/total_signals:.1%}")
    logger.info(f"   Features         : {len(FEATURE_COLS)}")
    logger.info(f"   Ready: python3 model_trainer.py")
    logger.info(f"{'═'*56}")


if __name__ == "__main__":
    asyncio.run(main())
