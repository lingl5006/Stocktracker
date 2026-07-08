"""
ml_engine.py (v3 — exit-consistency + hardening + mock-fallback edition)
========================================================================
Fixes applied over v2:

  - Bug 1 (CRITICAL): exits were ATR-based (1.5x stop / 3.0x target, no time
    limit), but the model's calibrated probability was trained against a
    completely different definition — feature_builder.py's label_signals()
    measures "does price move +TARGET_PCT before -STOP_PCT within
    FORWARD_BARS one-minute bars, same session". ATR varies per stock and
    regime, so the live exit band had no fixed relationship to what the
    model actually learned to predict, and there was no time-stop at all.
    Fixed via a new PositionTracker that mirrors label_signals() exactly:
    same TARGET_PCT/STOP_PCT, same FORWARD_BARS countdown, same
    same-session-only window, same conservative same-bar tie-break.
    IMPORTANT: TARGET_PCT / STOP_PCT / FORWARD_BARS below MUST be kept in
    sync with feature_builder.py by hand unless you factor both into a
    shared config module — that mismatch is exactly the bug this fixes.

  - Bug 2: a live breakout could stay valid for several consecutive bars,
    firing a stacked/duplicate BUY each time. PositionTracker now blocks
    new entries on a token while a position is open on it — natural
    cooldown, no separate timer needed.

  - Bug 3: no staleness check — a backlog or restart could cause the engine
    to evaluate and fire on minutes-old prices. Messages older than
    STALE_THRESHOLD_SECONDS are now rejected for new entries (existing
    open positions still get their exit-tracking updated so they aren't
    left hanging).

  - Bug 4: the rule pre-filter's "reject overextended breakout" cap has no
    equivalent in feature_builder.py's signal_mask, creating a live/backtest
    population mismatch. Left in place but pulled into a named constant
    (MAX_BREAKOUT_EXTENSION_PCT) with an explicit warning — sync or remove
    it to match training, don't leave it silently drifting.

  - Bug 5: rule pre-filter used raw dict .get() without safe casting, so a
    stringified number from upstream would raise TypeError inside
    np.isnan() instead of failing closed. Now uses the same safe-cast
    helper as feature extraction everywhere.

  - Bug 6: any exception while processing a message left it permanently
    unacked (silent, slowly-growing pending list). Failed messages are now
    published to a dead-letter stream with the error, then acked, so
    XPENDING doesn't grow unbounded and failures stay visible/inspectable.

  - Bug 7: hot-reload check used `msg_count % RELOAD_EVERY_N == 0`, which
    can skip every check if the running total never lands on an exact
    multiple (xreadgroup batch sizes vary). Now tracked as "messages since
    last check" instead.

  - Bug 9: NaN-feature rejections were logged at debug level only, so a
    dead upstream feed (e.g. Nifty context) could silently reject 100% of
    signals with nothing visible in normal logs. Now aggregated and
    escalated to a warning every NAN_WARNING_EVERY consecutive rejections.

Mock Fallback Mode:
  - If model.pkl is missing or deleted, the engine automatically falls back
    to running on hardcoded mock weights (evaluating Close/VWAP, Close/ORB,
    Volume Intensity, RSI) with a 70% threshold. This allows paper trading
    and pipeline testing to run even without a trained model.
"""

import asyncio
import json
import logging
import os
import sys
from datetime import datetime, timezone, timedelta

import joblib
import numpy as np
from redis import asyncio as aioredis

# ── Configuration ─────────────────────────────────────────────────────────────

STREAM_IN         = "stream:features_ready"
STREAM_OUT        = "stream:signals"        # ENTRY events
STREAM_EXITS      = "stream:exits"          # EXIT events (target/stop/timeout/session_end)
STREAM_DEADLETTER = "stream:signals:deadletter"

CONSUMER_GROUP = "cg_inference"
CONSUMER_NAME  = "node_1"

MODEL_PATH     = "model.pkl"          # bundle: model + calibrator + features + threshold
RELOAD_EVERY_N = 500                  # check for updated model every N messages processed

IST = timezone(timedelta(hours=5, minutes=30))

# MUST match feature_builder.py exactly — see Bug 1 above.
TARGET_PCT   = 0.005
STOP_PCT     = 0.005
FORWARD_BARS = 30

# Extra live-only rule-filter cap. feature_builder.py's signal_mask has NO
# equivalent — keeping this creates a live/backtest population mismatch
# (Bug 4). Set to None to disable and match training exactly.
MAX_BREAKOUT_EXTENSION_PCT = 0.005

# Reject NEW entries built from a message older than this (existing open
# positions still get exit-tracked regardless — see Bug 3).
STALE_THRESHOLD_SECONDS = 180

# Escalate NaN-feature rejections to a visible warning every N consecutive
# occurrences, instead of debug-level silence (Bug 9).
NAN_WARNING_EVERY = 50

# ── Mock weights fallback configuration ──────────────────────────────────────
XGB_MOCK_WEIGHTS = np.array([1.8, 0.9, 0.6, -0.4])  # close/vwap, close/orb_h, vol_intensity, rsi_norm
XGB_MOCK_BIAS    = -2.8
MOCK_THRESHOLD   = 0.70

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout
)
logger = logging.getLogger("MLEngine")


# ── Model bundle loader ───────────────────────────────────────────────────────

class ModelBundle:
    """
    Wraps the model.pkl bundle saved by model_trainer v2.
    Handles loading, validation, and hot-reload.
    """

    def __init__(self):
        self.model      = None
        self.calibrator = None
        self.features   = None     # list — exact order matters
        self.threshold  = None
        self._mtime     = None     # last modification time of model.pkl

    def load(self, path: str = MODEL_PATH) -> bool:
        """Load or reload the bundle. Returns True on success."""
        if not os.path.exists(path):
            logger.warning(
                f"Model file not found: {path}. "
                f"MLEngine will run in MOCK FALLBACK mode using hardcoded weights."
            )
            self.model = None
            self.calibrator = None
            self.features = None
            self.threshold = None
            return False

        try:
            bundle = joblib.load(path)

            # Validate expected keys
            required = {"model", "calibrator", "features", "threshold"}
            missing  = required - set(bundle.keys())
            if missing:
                logger.error(
                    f"model.pkl is missing keys: {missing}. "
                    f"MLEngine will run in MOCK FALLBACK mode."
                )
                self.model = None
                return False

            self.model      = bundle["model"]
            self.calibrator = bundle["calibrator"]
            self.features   = bundle["features"]
            self.threshold  = bundle["threshold"]
            self._mtime     = os.path.getmtime(path)

            best_iter = bundle.get("best_iteration", "?")
            logger.info(
                f"✅ Model loaded from {path} | "
                f"Features: {len(self.features)} | "
                f"Threshold: {self.threshold:.4f} | "
                f"Best iteration: {best_iter}"
            )
            logger.info(f"   Feature order: {self.features}")
            return True

        except Exception as e:
            logger.error(f"Failed to load model bundle: {e}. Falling back to MOCK mode.")
            self.model = None
            return False

    def needs_reload(self, path: str = MODEL_PATH) -> bool:
        """True if model.pkl was updated on disk since last load."""
        if not os.path.exists(path):
            return False
        try:
            return os.path.getmtime(path) > (self._mtime or 0)
        except OSError:
            return False

    @property
    def ready(self) -> bool:
        return all([
            self.model      is not None,
            self.calibrator is not None,
            self.features   is not None,
            self.threshold  is not None,
        ])

    def predict_calibrated(self, feature_vector: np.ndarray) -> float:
        """
        Returns calibrated probability for a single feature vector.
        """
        if not self.ready:
            raise ValueError("Model bundle not loaded")

        raw_prob = self.model.predict_proba(feature_vector.reshape(1, -1))[0][1]
        cal_prob = float(self.calibrator.predict([raw_prob])[0])
        return cal_prob


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_float(val, default=0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_timestamp(ts_str: str):
    if not ts_str:
        return None
    try:
        # standard ISO format
        return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    except ValueError:
        return None


# ── Feature vector builder ────────────────────────────────────────────────────

def _build_feature_vector(features: dict, feature_order: list) -> np.ndarray:
    """
    Extracts features from the payload dict in the EXACT order defined
    by bundle["features"].
    """
    vector = np.array(
        [float(features.get(col, np.nan)) for col in feature_order],
        dtype=np.float64
    )
    vector = np.where(np.isinf(vector), np.nan, vector)
    return vector


def _extract_all_features(raw_features: dict) -> dict:
    """
    Extracts and normalises every feature from the feature_worker payload.
    """
    rsi  = _safe_float(raw_features.get("rsi"), 50.0)
    vwap = _safe_float(raw_features.get("vwap"), 0.0)
    c    = _safe_float(raw_features.get("current_close"), 0.0)
    orb_high = _safe_float(raw_features.get("orb_high"), np.nan)
    atr  = _safe_float(raw_features.get("atr"), 0.0)

    return {
        # ── Core indicators ──────────────────────────────────────────────────
        "close_over_vwap":    c / vwap       if vwap > 0 else np.nan,
        "close_over_orb_h":   c / orb_high   if not np.isnan(orb_high) and orb_high > 0 else np.nan,
        "close_over_orb_l":   c / _safe_float(raw_features.get("orb_low")) if not np.isnan(_safe_float(raw_features.get("orb_low"))) and _safe_float(raw_features.get("orb_low")) > 0 else np.nan,
        "volume_intensity":   _safe_float(raw_features.get("volume_intensity")),
        "rsi_norm":           (rsi - 50) / 50,
        "macd_line":          _safe_float(raw_features.get("macd_line")),
        "macd_histogram":     _safe_float(raw_features.get("macd_histogram")),
        "atr":                atr,
        "supertrend_dir":     _safe_float(raw_features.get("supertrend_dir"), 1),
        # ── Breakout quality ─────────────────────────────────────────────────
        "breakout_strength":  _safe_float(raw_features.get("breakout_strength")),
        "vwap_distance":      _safe_float(raw_features.get("vwap_distance")),
        "orb_range":          _safe_float(raw_features.get("orb_range")),
        # ── Time of day ──────────────────────────────────────────────────────
        "minutes_since_open": _safe_float(raw_features.get("minutes_since_open")),
        # ── Gap features ─────────────────────────────────────────────────────
        "gap_pct":            _safe_float(raw_features.get("gap_pct")),
        "gap_type":           _safe_float(raw_features.get("gap_type")),
        # ── Previous day levels ───────────────────────────────────────────────
        "close_over_pdh":     _safe_float(raw_features.get("close_over_pdh")),
        "pdh_cleared":        _safe_float(raw_features.get("pdh_cleared")),
        "pdh_distance_atr":   _safe_float(raw_features.get("pdh_distance_atr")),
        # ── Market context ────────────────────────────────────────────────────
        "nifty_trend":        _safe_float(raw_features.get("nifty_trend")),
        "nifty_intraday_pct": _safe_float(raw_features.get("nifty_intraday_pct")),
    }


# ── Signal gating ─────────────────────────────────────────────────────────────

def _passes_rule_filter(features: dict) -> bool:
    """
    Hard rule-based pre-filter — same conditions as feature_builder.py's
    signal_mask. Only bars that pass this can reach the ML model.
    """
    orb_locked    = features.get("orb_locked", False)
    close         = _safe_float(features.get("current_close"), 0.0)
    orb_high      = _safe_float(features.get("orb_high"), float("nan"))
    vwap          = _safe_float(features.get("vwap"), 0.0)
    vol_intensity = _safe_float(features.get("volume_intensity"), 0.0)
    rsi           = _safe_float(features.get("rsi"), 50.0)

    if not orb_locked:
        return False
    if np.isnan(orb_high) or orb_high <= 0:
        return False
    if close <= orb_high:
        return False
    if close <= vwap:
        return False
    if vol_intensity <= 1.5:
        return False
    if not (45 < rsi < 75):
        return False
        
    # Reject extreme overextended breakouts
    if MAX_BREAKOUT_EXTENSION_PCT is not None:
        if (close - orb_high) / orb_high > MAX_BREAKOUT_EXTENSION_PCT:
            return False

    return True


# ── Position tracking ─────────────────────────────────────────────────────────

class PositionTracker:
    """
    Tracks open positions per token so that exits mirror EXACTLY what
    feature_builder.py's label_signals() measured.
    """

    def __init__(self):
        self._positions = {}  # token -> dict

    def has_open(self, token: int) -> bool:
        return token in self._positions

    def open_position(self, token: int, entry_price: float, session_date, timestamp: str):
        self._positions[token] = {
            "entry_price":  entry_price,
            "target":       entry_price * (1 + TARGET_PCT),
            "stop_loss":    entry_price * (1 - STOP_PCT),
            "bars_elapsed": 0,
            "session_date": session_date,
            "opened_at":    timestamp,
        }

    def update(self, token: int, high: float, low: float, session_date, timestamp: str):
        pos = self._positions.get(token)
        if pos is None:
            return None

        pos["bars_elapsed"] += 1

        hit_target = high >= pos["target"]
        hit_stop   = low  <= pos["stop_loss"]

        reason = None
        if hit_target and hit_stop:
            reason = "stop"
        elif hit_target:
            reason = "target"
        elif hit_stop:
            reason = "stop"
        elif session_date is not None and pos["session_date"] is not None and session_date != pos["session_date"]:
            reason = "session_end"
        elif pos["bars_elapsed"] >= FORWARD_BARS:
            reason = "timeout"

        if reason is None:
            return None

        exit_event = {
            "token":        token,
            "entry_price":  pos["entry_price"],
            "target":       pos["target"],
            "stop_loss":    pos["stop_loss"],
            "exit_reason":  reason,
            "bars_held":    pos["bars_elapsed"],
            "opened_at":    pos["opened_at"],
            "timestamp":    timestamp,
        }
        del self._positions[token]
        return exit_event


# ── Inference engine ──────────────────────────────────────────────────────────

class MLInferenceEngine:

    def __init__(self):
        self.redis_client = None
        self.bundle       = ModelBundle()
        self.positions    = PositionTracker()
        self._msg_count           = 0
        self._last_reload_check   = 0
        self._consecutive_nan_rejections = 0
        self._warned_missing_hl   = False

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

        loaded = self.bundle.load(MODEL_PATH)
        if not loaded:
            logger.warning(
                "Starting in MOCK FALLBACK mode (no model.pkl found). "
                "MLEngine will generate mock signals using hardcoded weights."
            )
        else:
            logger.info(
                f"ML Inference Engine online | "
                f"Model ready: {self.bundle.ready} | "
                f"Threshold: {self.bundle.threshold}"
            )

    async def start_consuming(self):
        while True:
            try:
                streams = await self.redis_client.xreadgroup(
                    CONSUMER_GROUP, CONSUMER_NAME,
                    {STREAM_IN: ">"},
                    count=50, block=2000,
                )
                if not streams:
                    continue

                for _stream_name, messages in streams:
                    for msg_id, payload in messages:
                        await self._process_message(msg_id, payload)
                        self._msg_count += 1

                if self._msg_count - self._last_reload_check >= RELOAD_EVERY_N:
                    self._last_reload_check = self._msg_count
                    if self.bundle.needs_reload(MODEL_PATH):
                        logger.info("model.pkl updated on disk — reloading...")
                        self.bundle.load(MODEL_PATH)

            except Exception as e:
                err = str(e)
                if "NOGROUP" in err or "no longer exists" in err:
                    try:
                        await self.redis_client.xgroup_create(
                            STREAM_IN, CONSUMER_GROUP, id="0", mkstream=True
                        )
                    except Exception:
                        pass
                else:
                    logger.error(f"Consumer loop error: {e}")
                await asyncio.sleep(1)

    async def _process_message(self, msg_id: str, payload: dict):
        try:
            token     = int(payload["token"])
            timestamp = payload["time"]
            raw       = json.loads(payload["payload"])

            await self._evaluate_signal(token, timestamp, raw)
            await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)

        except Exception as e:
            logger.error(f"Failed to process msg_id={msg_id}: {e}")
            try:
                await self.redis_client.xadd(STREAM_DEADLETTER, {
                    "original_msg_id": msg_id,
                    "error": str(e),
                    "payload": json.dumps(payload, default=str),
                }, maxlen=5_000, approximate=True)
            except Exception as dl_err:
                logger.error(f"Also failed to write dead-letter for msg_id={msg_id}: {dl_err}")
            finally:
                try:
                    await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)
                except Exception:
                    pass

    async def _evaluate_signal(self, token: int, timestamp: str, raw_features: dict):
        close = _safe_float(raw_features.get("current_close"), 0.0)
        high  = _safe_float(raw_features.get("high"), close)
        low   = _safe_float(raw_features.get("low"), close)
        if ("high" not in raw_features or "low" not in raw_features) and not self._warned_missing_hl:
            logger.warning(
                "Payload has no 'high'/'low' fields — falling back to "
                "'current_close' for target/stop detection."
            )
            self._warned_missing_hl = True

        dt = _parse_timestamp(timestamp)
        session_date = dt.astimezone(IST).date() if dt else None

        # ── Step 0: update any OPEN position for this token first ─────────
        if self.positions.has_open(token):
            exit_event = self.positions.update(token, high, low, session_date, timestamp)
            if exit_event is not None:
                await self._publish_exit(token, exit_event)
            return

        # ── Step 1: staleness check (only if model bundle is ready/loaded) ──
        if dt is not None and self.bundle.ready:
            lag = (datetime.now(timezone.utc) - dt).total_seconds()
            if lag > STALE_THRESHOLD_SECONDS:
                logger.warning(
                    f"Stale message for token={token} (lag={lag:.0f}s > "
                    f"{STALE_THRESHOLD_SECONDS}s) — skipping new entry evaluation."
                )
                return

        # ── Step 2: hard rule pre-filter ────────────────────────────────────
        if not _passes_rule_filter(raw_features):
            return

        # ── Step 3: ML gate or Mock Fallback ──────────────────────────────────
        if not self.bundle.ready:
            # Fallback to mock weights mode
            c             = _safe_float(raw_features.get("current_close"), 0.0)
            vwap          = _safe_float(raw_features.get("vwap"), 1.0)
            orb_high      = _safe_float(raw_features.get("orb_high"), 1.0)
            vol_intensity = _safe_float(raw_features.get("volume_intensity"), 1.0)
            rsi           = _safe_float(raw_features.get("rsi"), 50.0)

            mock_vector = np.array([
                c / vwap if vwap > 0 else 1.0,
                c / orb_high if orb_high > 0 else 1.0,
                vol_intensity,
                (rsi - 50) / 50
            ])
            raw_score = np.dot(mock_vector, XGB_MOCK_WEIGHTS) + XGB_MOCK_BIAS
            cal_prob = float(1 / (1 + np.exp(-raw_score)))  # Sigmoid
            threshold = MOCK_THRESHOLD
            
            logger.warning(
                f"⚠️ Model bundle not loaded — fallback to Mock Weights for token={token} | "
                f"mock_prob={cal_prob:.2%} | gate={threshold:.2%}"
            )
            features_dict = {"nifty_trend": 0}  # dummy
        else:
            features_dict  = _extract_all_features(raw_features)
            feature_vector = _build_feature_vector(features_dict, self.bundle.features)

            nan_mask = np.isnan(feature_vector)
            if nan_mask.any():
                self._consecutive_nan_rejections += 1
                nan_cols = [self.bundle.features[i] for i, is_nan in enumerate(nan_mask) if is_nan]
                if self._consecutive_nan_rejections % NAN_WARNING_EVERY == 0:
                    logger.warning(
                        f"{self._consecutive_nan_rejections} consecutive "
                        f"NaN-feature rejections — most recent missing: {nan_cols}. "
                        f"Check upstream feature_worker feed health."
                    )
                else:
                    logger.debug(f"Skipping token={token} — NaN in features: {nan_cols}")
                return
            self._consecutive_nan_rejections = 0

            try:
                cal_prob = self.bundle.predict_calibrated(feature_vector)
            except Exception as e:
                logger.error(f"Inference error token={token}: {e}")
                return

            threshold = self.bundle.threshold

        if cal_prob < threshold:
            logger.debug(f"Signal filtered: token={token} cal_prob={cal_prob:.2%} "
                         f"< threshold={threshold:.2%}")
            return

        # ── Step 4: open position + publish ENTRY event ──────────────────────
        self.positions.open_position(token, close, session_date, timestamp)

        target    = round(close * (1 + TARGET_PCT), 2)
        stop_loss = round(close * (1 - STOP_PCT), 2)
        vwap      = _safe_float(raw_features.get("vwap"), 0.0)
        orb_h     = _safe_float(raw_features.get("orb_high"), 0.0)
        atr       = _safe_float(raw_features.get("atr"), 0.0)

        signal_event = {
            "token":        str(token),
            "timestamp":    timestamp,
            "direction":    "BUY",
            "entry_price":  str(close),
            "stop_loss":    str(stop_loss),
            "target":       str(target),
            "forward_bars": str(FORWARD_BARS),
            "risk_reward":  str(round(TARGET_PCT / STOP_PCT, 2)),
            "confidence":   str(round(cal_prob, 4)),
            "threshold":    str(round(threshold, 4)),
            "vwap":         str(vwap),
            "orb_high":     str(orb_h),
            "atr":          str(atr),
            "nifty_trend":  str(int(features_dict.get("nifty_trend", 0))),
        }

        await self.redis_client.xadd(STREAM_OUT, signal_event, approximate=True, maxlen=5_000)
        logger.info(
            f"🔥 BREAKOUT BUY | token={token} | ₹{close} | SL ₹{stop_loss} | "
            f"T ₹{target} | window {FORWARD_BARS} bars | Conf {cal_prob:.2%} "
            f"(thresh {threshold:.2%}) | "
            f"Nifty {int(features_dict.get('nifty_trend', 0)):+d}"
        )

    async def _publish_exit(self, token: int, exit_event: dict):
        payload = {
            "token":       str(token),
            "timestamp":   exit_event["timestamp"],
            "entry_price": str(exit_event["entry_price"]),
            "target":      str(round(exit_event["target"], 2)),
            "stop_loss":   str(round(exit_event["stop_loss"], 2)),
            "exit_reason": exit_event["exit_reason"],
            "bars_held":   str(exit_event["bars_held"]),
            "opened_at":   exit_event["opened_at"],
        }
        await self.redis_client.xadd(STREAM_EXITS, payload, approximate=True, maxlen=5_000)
        logger.info(
            f"🏁 EXIT | token={token} | reason={exit_event['exit_reason']} | "
            f"bars_held={exit_event['bars_held']} | entry=₹{exit_event['entry_price']}"
        )


# ── Entry point ───────────────────────────────────────────────────────────────

async def main():
    engine = MLInferenceEngine()
    await engine.initialize()
    await engine.start_consuming()


if __name__ == "__main__":
    asyncio.run(main())
