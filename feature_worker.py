import asyncio
import json
import logging
import sys
import numpy as np
from datetime import datetime, timezone, timedelta
from collections import deque
from redis import asyncio as aioredis

# ── Config ────────────────────────────────────────────────────────────────────
STREAM_IN       = "stream:bars_complete"
STREAM_OUT      = "stream:features_ready"
CONSUMER_GROUP  = "cg_features"
CONSUMER_NAME   = "feature_node_1"
DB_URI          = "postgresql://postgres:quant_secret_pass@localhost:5432/alpha_tracker"

IST             = timezone(timedelta(hours=5, minutes=30))
SESSION_OPEN    = (9,  15)
SESSION_CLOSE   = (15, 30)
ORB_END         = (9,  30)   # levels freeze after this

RSI_PERIOD      = 14
MACD_FAST       = 12
MACD_SLOW       = 26
MACD_SIGNAL     = 9
ATR_PERIOD      = 14
SUPERTREND_ATR  = 10
SUPERTREND_MULT = 3.0
MIN_BARS        = 3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout
)
logger = logging.getLogger("FeatureWorker")


class TokenSession:
    def __init__(self, token):
        self.token = token
        self._reset()

    def _reset(self):
        # VWAP
        self.cum_tp_vol  = 0.0
        self.cum_vol     = 0.0
        # ORB
        self.orb_high    = float("nan")
        self.orb_low     = float("nan")
        self.orb_locked  = False
        # Volume
        self.vol_sum     = 0.0
        self.vol_count   = 0
        # Price history
        maxlen = max(MACD_SLOW + MACD_SIGNAL + 5, ATR_PERIOD + 5, RSI_PERIOD + 5)
        self.closes      = deque(maxlen=maxlen)
        self.highs       = deque(maxlen=maxlen)
        self.lows        = deque(maxlen=maxlen)
        # RSI
        self.rsi_avg_gain = 0.0
        self.rsi_avg_loss = 0.0
        self.rsi_seeded   = False
        # MACD EMAs
        self.ema_fast    = None
        self.ema_slow    = None
        self.ema_signal  = None
        # ATR (14)
        self.atr_value   = None
        self.prev_close  = None
        # Supertrend (10, 3.0)
        self.st_atr      = None
        self.st_direction = 1
        self.st_upper    = None
        self.st_lower    = None
        # Session
        self.bar_count   = 0
        self.session_date = None


class FeatureWorker:
    def __init__(self):
        self.redis_client = None
        self.sessions     = {}
        self._db_pool     = None

    async def initialize(self):
        self.redis_client = await aioredis.from_url(
            "redis://localhost:6379", decode_responses=True
        )
        try:
            await self.redis_client.xgroup_create(
                STREAM_IN, CONSUMER_GROUP, id="0", mkstream=True
            )
        except Exception:
            pass
        logger.info("Feature Worker online — Incremental engine ready.")

    async def start_consuming(self):
        while True:
            try:
                streams = await self.redis_client.xreadgroup(
                    CONSUMER_GROUP, CONSUMER_NAME,
                    {STREAM_IN: ">"}, count=50, block=2000
                )
                if not streams:
                    continue
                for _, messages in streams:
                    for msg_id, payload in messages:
                        await self._process_bar(msg_id, payload)
            except Exception as e:
                err = str(e)
                if "NOGROUP" in err or "no longer exists" in err:
                    logger.warning("Stream/group lost — recreating consumer group...")
                    try:
                        await self.redis_client.xgroup_create(
                            STREAM_IN, CONSUMER_GROUP, id="0", mkstream=True
                        )
                        logger.info("Consumer group recreated.")
                    except Exception:
                        pass
                else:
                    logger.error(f"Consumer loop error: {e}")
                await asyncio.sleep(1)

    async def _process_bar(self, msg_id, payload):
        try:
            token    = int(payload["token"])
            bar_time = datetime.fromisoformat(payload["time"])
            if bar_time.tzinfo is None:
                bar_time = bar_time.replace(tzinfo=timezone.utc)
            bar_time_ist = bar_time.astimezone(IST)
            bar_hm = (bar_time_ist.hour, bar_time_ist.minute)

            # Outside NSE session — discard
            if bar_hm < SESSION_OPEN or bar_hm >= SESSION_CLOSE:
                await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)
                return

            session_date = bar_time_ist.strftime("%Y-%m-%d")
            s = self.sessions.get(token)
            if s is None:
                s = TokenSession(token)
                self.sessions[token] = s

            if s.session_date != session_date:
                s._reset()
                s.session_date = session_date
                logger.info(f"Session reset token={token} date={session_date}")

            bar = await self._fetch_bar(token, bar_time)
            if bar is None:
                logger.warning(f"Bar not in DB: token={token} time={bar_time}")
                await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)
                return

            o = float(bar["open"])
            h = float(bar["high"])
            l = float(bar["low"])
            c = float(bar["close"])
            vol = int(bar["volume"])

            features = self._compute(s, bar_hm, o, h, l, c, vol)
            if features is None:
                await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)
                return

            await self.redis_client.xadd(
                STREAM_OUT,
                {"token": str(token), "time": payload["time"],
                 "payload": json.dumps(features)},
                approximate=True, maxlen=20_000
            )
            logger.info(
                f"Features: token={token} close={c} vwap={features['vwap']:.2f} "
                f"orb_h={features['orb_high']} locked={features['orb_locked']} "
                f"vol_int={features['volume_intensity']:.2f} rsi={features['rsi']:.1f}"
            )
            # xack only after successful publish
            await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)

        except Exception as e:
            logger.error(f"Bar processing error (msg_id={msg_id}): {e}")

    async def _fetch_bar(self, token, bar_time):
        import asyncpg
        if self._db_pool is None:
            self._db_pool = await asyncpg.create_pool(DB_URI, min_size=2, max_size=10)
        async with self._db_pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT open, high, low, close, volume FROM stock_bars_1m "
                "WHERE instrument_token=$1 AND time=$2",
                token, bar_time
            )
        return dict(row) if row else None

    def _compute(self, s, bar_hm, o, h, l, c, vol):
        s.bar_count += 1

        # ── VWAP ─────────────────────────────────────────────────────────────
        tp = (h + l + c) / 3
        s.cum_tp_vol += tp * vol
        s.cum_vol    += vol
        vwap = s.cum_tp_vol / s.cum_vol if s.cum_vol > 0 else c

        # ── ORB ──────────────────────────────────────────────────────────────
        if bar_hm >= ORB_END and not s.orb_locked:
            s.orb_locked = True
            logger.info(f"ORB LOCKED token={s.token} H={s.orb_high} L={s.orb_low}")

        if not s.orb_locked:
            s.orb_high = h if np.isnan(s.orb_high) else max(s.orb_high, h)
            s.orb_low  = l if np.isnan(s.orb_low)  else min(s.orb_low, l)

        # ── Volume intensity ──────────────────────────────────────────────────
        s.vol_sum   += vol
        s.vol_count += 1
        avg_vol      = s.vol_sum / s.vol_count
        vol_intensity = vol / avg_vol if avg_vol > 0 else 0.0

        # ── ATR (14, Wilder) ─────────────────────────────────────────────────
        tr = (h - l) if s.prev_close is None else max(
            h - l, abs(h - s.prev_close), abs(l - s.prev_close)
        )
        s.atr_value = tr if s.atr_value is None else (
            ((ATR_PERIOD - 1) * s.atr_value + tr) / ATR_PERIOD
        )
        s.prev_close = c

        # ── RSI (14, Wilder) ─────────────────────────────────────────────────
        s.closes.append(c)
        s.highs.append(h)
        s.lows.append(l)
        rsi = 50.0
        if len(s.closes) >= 2:
            delta = s.closes[-1] - s.closes[-2]
            gain  = max(delta,  0.0)
            loss  = max(-delta, 0.0)
            if not s.rsi_seeded and len(s.closes) >= RSI_PERIOD + 1:
                gains  = [max(s.closes[i] - s.closes[i-1], 0) for i in range(1, RSI_PERIOD+1)]
                losses = [max(s.closes[i-1] - s.closes[i], 0) for i in range(1, RSI_PERIOD+1)]
                s.rsi_avg_gain = np.mean(gains)
                s.rsi_avg_loss = np.mean(losses)
                s.rsi_seeded   = True
            if s.rsi_seeded:
                s.rsi_avg_gain = ((RSI_PERIOD-1)*s.rsi_avg_gain + gain) / RSI_PERIOD
                s.rsi_avg_loss = ((RSI_PERIOD-1)*s.rsi_avg_loss + loss) / RSI_PERIOD
                rsi = 100.0 if s.rsi_avg_loss == 0 else 100 - (100/(1+(s.rsi_avg_gain/s.rsi_avg_loss)))

        # ── MACD (12, 26, 9) ─────────────────────────────────────────────────
        kf = 2/(MACD_FAST+1);   ks = 2/(MACD_SLOW+1);   kg = 2/(MACD_SIGNAL+1)
        s.ema_fast   = c if s.ema_fast   is None else c*kf + s.ema_fast*(1-kf)
        s.ema_slow   = c if s.ema_slow   is None else c*ks + s.ema_slow*(1-ks)
        macd_line    = s.ema_fast - s.ema_slow
        s.ema_signal = macd_line if s.ema_signal is None else macd_line*kg + s.ema_signal*(1-kg)
        macd_hist    = macd_line - s.ema_signal

        # ── Supertrend (10, 3.0) ─────────────────────────────────────────────
        st_tr = (h-l) if len(s.closes) < 2 else max(
            h-l, abs(h-s.closes[-2]), abs(l-s.closes[-2])
        )
        s.st_atr = st_tr if s.st_atr is None else ((SUPERTREND_ATR-1)*s.st_atr + st_tr)/SUPERTREND_ATR
        mid      = (h+l)/2
        b_upper  = mid + SUPERTREND_MULT * s.st_atr
        b_lower  = mid - SUPERTREND_MULT * s.st_atr
        prev_u, prev_l = s.st_upper, s.st_lower
        if prev_u is None:
            s.st_upper = b_upper; s.st_lower = b_lower
        else:
            s.st_upper = min(b_upper, prev_u) if len(s.closes) >= 2 and s.closes[-2] > prev_u else b_upper
            s.st_lower = max(b_lower, prev_l) if len(s.closes) >= 2 and s.closes[-2] < prev_l else b_lower
            if   c > prev_u: s.st_direction =  1
            elif c < prev_l: s.st_direction = -1
        st_level = s.st_lower if s.st_direction == 1 else s.st_upper

        if s.bar_count < MIN_BARS:
            return None

        return {
            # Price
            "current_close":        round(c,    2),
            "current_high":         round(h,    2),
            "current_low":          round(l,    2),
            "current_open":         round(o,    2),
            "current_volume":       int(vol),
            # VWAP
            "vwap":                 round(vwap, 4),
            # ORB — ml_engine checks orb_locked before evaluating breakout
            "orb_high":             round(s.orb_high, 2) if not np.isnan(s.orb_high) else float("nan"),
            "orb_low":              round(s.orb_low,  2) if not np.isnan(s.orb_low)  else float("nan"),
            "orb_locked":           s.orb_locked,
            # Volume
            "volume_intensity":     round(vol_intensity, 4),
            "avg_session_volume":   round(avg_vol, 2),
            # RSI
            "rsi":                  round(rsi,       2),
            # MACD
            "macd_line":            round(macd_line,  4),
            "macd_signal":          round(s.ema_signal, 4),
            "macd_histogram":       round(macd_hist,  4),
            # ATR
            "atr":                  round(s.atr_value, 4),
            # Supertrend
            "supertrend_level":     round(st_level,   2),
            "supertrend_direction": s.st_direction,
            # Session
            "bar_count":            s.bar_count,
            "session_date":         s.session_date,
        }


async def main():
    worker = FeatureWorker()
    await worker.initialize()
    await worker.start_consuming()

if __name__ == "__main__":
    asyncio.run(main())
