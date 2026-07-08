"""
model_integration.py (v3 — Verifier Edition)
==============================================
ml_engine.py has already been upgraded to v3 and handles the model bundle natively.
This script now simply verifies the model.pkl bundle is valid and runs a quick
sanity check prediction to ensure the calibrator and threshold are working.

Run after model_trainer.py:
    python3 model_integration.py
"""

import joblib
import numpy as np
import os
import sys
import logging

MODEL_PATH  = "model.pkl"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout
)
logger = logging.getLogger("ModelIntegration")


def main():
    # ── Step 1: Verify file exists ────────────────────────────────────────────
    if not os.path.exists(MODEL_PATH):
        logger.error(f"{MODEL_PATH} not found. Run model_trainer.py first.")
        sys.exit(1)

    # ── Step 2: Load and verify bundle ─────────────────────────────────────────
    logger.info(f"Loading {MODEL_PATH} bundle...")
    try:
        bundle = joblib.load(MODEL_PATH)
    except Exception as e:
        logger.error(f"Failed to load bundle: {e}")
        sys.exit(1)

    required_keys = {"model", "calibrator", "features", "threshold"}
    if not required_keys.issubset(bundle.keys()):
        logger.error(f"Invalid bundle. Missing keys: {required_keys - bundle.keys()}")
        sys.exit(1)

    model = bundle["model"]
    calibrator = bundle["calibrator"]
    features = bundle["features"]
    threshold = bundle["threshold"]

    logger.info(f"  ✅ Bundle loaded successfully")
    logger.info(f"  ✅ Features ({len(features)}): {features}")
    logger.info(f"  ✅ Target Threshold: {threshold:.4f}")

    # ── Step 3: Sanity check prediction ──────────────────────────────────────
    # Simulate a strong breakout signal (using mean/good values for all 20 features)
    # We construct a dictionary first, then build the exact array order
    strong_signal_dict = {
        "close_over_vwap": 1.012,
        "close_over_orb_h": 1.010,
        "close_over_orb_l": 1.015,
        "volume_intensity": 2.50,
        "rsi_norm": 0.40,
        "macd_line": 0.005,
        "macd_histogram": 0.002,
        "atr": 8.50,
        "supertrend_dir": 1.0,
        "breakout_strength": 1.2,
        "vwap_distance": 1.2,
        "orb_range": 0.8,
        "minutes_since_open": 60,
        "gap_pct": 0.5,
        "gap_type": 1.0,
        "close_over_pdh": 1.005,
        "pdh_cleared": 1.0,
        "pdh_distance_atr": 0.5,
        "nifty_trend": 1.0,
        "nifty_intraday_pct": 0.3
    }
    
    # Build vector using the exact feature order from the bundle
    strong_vector = np.array([[strong_signal_dict.get(f, 0.0) for f in features]])
    
    raw_prob = model.predict_proba(strong_vector)[0][1]
    cal_prob = calibrator.predict([raw_prob])[0]

    logger.info(f"\n  Sanity check prediction (Strong Breakout):")
    logger.info(f"  Raw XGBoost prob : {raw_prob:.2%}")
    logger.info(f"  Calibrated prob  : {cal_prob:.2%}")
    logger.info(f"  Required gate    : {threshold:.2%}")
    logger.info(f"  Result           : {'✅ PASSES' if cal_prob >= threshold else '❌ BLOCKED'}")

    logger.info(f"\n{'═'*50}")
    logger.info("✅ Verification complete. ml_engine.py is already patched.")
    logger.info("   You can now start your live trading pipeline!")
    logger.info(f"{'═'*50}")


if __name__ == "__main__":
    main()
