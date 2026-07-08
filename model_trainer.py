"""
model_trainer.py
================
Trains an XGBoost classifier on the labelled VWAP-ORB signal data
produced by feature_builder.py.

Key design decisions:
  - Walk-forward validation (no look-ahead bias) — trains on past,
    tests on future, mimicking real trading conditions
  - Class weight balancing — handles imbalanced win/loss ratios
  - Saves the trained model as model.pkl for ml_engine.py to load
  - Prints full accuracy report with precision, recall, F1

Run after feature_builder.py:
    python3 model_trainer.py

Requirements:
    pip install xgboost scikit-learn pandas numpy joblib
"""

import pandas as pd
import numpy as np
import joblib
import logging
import sys
from datetime import datetime
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, precision_score, recall_score, f1_score
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

INPUT_CSV   = "training_data.csv"
MODEL_PATH  = "model.pkl"
SCALER_PATH = "scaler.pkl"

# Walk-forward split — train on first 70%, validate on next 15%, test on last 15%
TRAIN_PCT   = 0.70
VAL_PCT     = 0.15
# TEST_PCT  = 0.15  (remainder)

# XGBoost hyperparameters — tuned for binary classification on financial signals
XGB_PARAMS = {
    "n_estimators":       500,
    "max_depth":          4,        # shallow trees prevent overfitting
    "learning_rate":      0.05,
    "subsample":          0.8,
    "colsample_bytree":   0.8,
    "min_child_weight":   5,       # requires 10+ samples per leaf
    "gamma":              0.05,      # minimum split gain
    "reg_alpha":          0.1,      # L1 regularisation
    "reg_lambda":         1.0,      # L2 regularisation
    "scale_pos_weight":   None,     # set dynamically from class ratio
    "objective":          "binary:logistic",
    "eval_metric":        "auc",
    
    "random_state":       42,
    "n_jobs":             -1,
}

FEATURE_COLS = [
    # Core indicators (original)
    "close_over_vwap",
    "close_over_orb_h",
    "close_over_orb_l",
    "volume_intensity",
    "rsi_norm",
    "macd_line",
    "macd_histogram",
    "atr",
    "supertrend_dir",
    # Breakout quality (v4 — were computed but missing from trainer)
    "breakout_strength",
    "vwap_distance",
    "orb_range",
    # Time of day (v4)
    "minutes_since_open",
    # Gap features (v4)
    "gap_pct",
    "gap_type",
    # Previous day levels (v4)
    "close_over_pdh",
    "pdh_cleared",
    "pdh_distance_atr",
    # Market context — Nifty 50 (v5)
    "nifty_trend",
    "nifty_intraday_pct",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout
)
logger = logging.getLogger("ModelTrainer")


def walk_forward_split(df: pd.DataFrame):
    """
    Splits chronologically — no shuffling.
    Financial data must always be split in time order to avoid
    look-ahead bias (training on future data to predict the past).
    """
    n = len(df)
    train_end = int(n * TRAIN_PCT)
    val_end   = int(n * (TRAIN_PCT + VAL_PCT))

    train = df.iloc[:train_end].copy()
    val   = df.iloc[train_end:val_end].copy()
    test  = df.iloc[val_end:].copy()

    return train, val, test


def print_metrics(name: str, y_true, y_pred, y_prob):
    auc  = roc_auc_score(y_true, y_prob)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    acc  = (y_true == y_pred).mean()

    logger.info(f"\n{'─'*44}")
    logger.info(f"  {name} Results")
    logger.info(f"{'─'*44}")
    logger.info(f"  Accuracy  : {acc:.2%}")
    logger.info(f"  Precision : {prec:.2%}  (of predicted BUYs, how many won)")
    logger.info(f"  Recall    : {rec:.2%}  (of actual winners, how many caught)")
    logger.info(f"  F1 Score  : {f1:.4f}")
    logger.info(f"  ROC-AUC   : {auc:.4f}")
    logger.info(f"\n  Confusion Matrix (actual↓ predicted→):")
    cm = confusion_matrix(y_true, y_pred)
    logger.info(f"           Pred=0   Pred=1")
    logger.info(f"  True=0   {cm[0][0]:6d}   {cm[0][1]:6d}  (losers)")
    logger.info(f"  True=1   {cm[1][0]:6d}   {cm[1][1]:6d}  (winners)")

    return {"accuracy": acc, "precision": prec, "recall": rec,
            "f1": f1, "auc": auc}


def main():
    logger.info(f"Loading training data from {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)

    logger.info(f"Loaded {len(df):,} signal bars")
    logger.info(f"  Winners (label=1): {df['label'].sum():.0f} "
                f"({df['label'].mean():.1%})")
    logger.info(f"  Losers  (label=0): {(1-df['label']).sum():.0f}")

    # Drop rows with NaN features
    df = df.dropna(subset=FEATURE_COLS)
    logger.info(f"After dropping NaN rows: {len(df):,} samples")

    if len(df) < 100:
        logger.error(
            "Too few samples to train reliably. "
            "Add more instruments to WATCHLIST in data_downloader.py "
            "or extend the date range."
        )
        return

    # Walk-forward split
    train_df, val_df, test_df = walk_forward_split(df)
    logger.info(
        f"\nWalk-forward split:"
        f"\n  Train : {len(train_df):,} bars "
        f"({train_df['time'].min().date()} → {train_df['time'].max().date()})"
        f"\n  Val   : {len(val_df):,} bars "
        f"({val_df['time'].min().date()} → {val_df['time'].max().date()})"
        f"\n  Test  : {len(test_df):,} bars "
        f"({test_df['time'].min().date()} → {test_df['time'].max().date()})"
    )

    X_train = train_df[FEATURE_COLS].values
    y_train = train_df["label"].values.astype(int)
    X_val   = val_df[FEATURE_COLS].values
    y_val   = val_df["label"].values.astype(int)
    X_test  = test_df[FEATURE_COLS].values
    y_test  = test_df["label"].values.astype(int)

    # Scale features — XGBoost doesn't strictly need it but helps
    # with convergence on features with very different magnitudes
    scaler   = StandardScaler()
    X_train  = scaler.fit_transform(X_train)
    X_val    = scaler.transform(X_val)
    X_test   = scaler.transform(X_test)

    # Class weight — penalise the model more for missing winners
    n_neg    = (y_train == 0).sum()
    n_pos    = (y_train == 1).sum()
    spw      = n_neg / n_pos if n_pos > 0 else 1.0
    logger.info(f"\nClass imbalance ratio: {spw:.2f}x "
                f"(scale_pos_weight set to {spw:.2f})")

    # Train
    params = XGB_PARAMS.copy()
    params["scale_pos_weight"] = spw
    model  = XGBClassifier(**params)

    logger.info("\nTraining XGBoost model...")
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
        early_stopping_rounds=30,   # stop if val AUC stops improving
    )

    # Validate
    val_prob = model.predict_proba(X_val)[:, 1]
    val_pred = (val_prob >= 0.70).astype(int)   # apply 70% gate
    val_metrics = print_metrics("Validation", y_val, val_pred, val_prob)

    # Test (final holdout — look at this only once)
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= 0.70).astype(int)
    test_metrics = print_metrics("Test (holdout)", y_test, test_pred, test_prob)

    # Feature importance
    logger.info(f"\n{'─'*44}")
    logger.info("  Feature Importance (gain)")
    logger.info(f"{'─'*44}")
    importances = model.feature_importances_
    for feat, imp in sorted(zip(FEATURE_COLS, importances),
                            key=lambda x: x[1], reverse=True):
        bar = "█" * int(imp * 40)
        logger.info(f"  {feat:<22} {imp:.4f}  {bar}")

    # Save model and scaler
    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    logger.info(f"\n{'═'*50}")
    logger.info(f"✅ Model saved: {MODEL_PATH}")
    logger.info(f"✅ Scaler saved: {SCALER_PATH}")
    logger.info(f"   Test accuracy : {test_metrics['accuracy']:.2%}")
    logger.info(f"   Test precision: {test_metrics['precision']:.2%}")
    logger.info(f"   Test AUC      : {test_metrics['auc']:.4f}")
    logger.info(f"\n   Next: python3 model_integration.py")
    logger.info(f"{'═'*50}")


if __name__ == "__main__":
    main()
