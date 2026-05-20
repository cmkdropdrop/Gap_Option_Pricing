#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
gap_lstm_hedge_backtest.py

Backtest helper for evaluating LSTM-based gap-option hedging.

The script combines:
- weekly gap-option trades from gap_option_pricer.py,
- fresh walk-forward LSTM predictions trained through gap_event_lstm.py,
- a simple short hedge rule that opens a BTC short when the LSTM emits an alert.

The goal is not to claim an executable market hedge. It is a reproducible first
test of whether the LSTM signal would have produced profitable short exposure
early enough to offset the realized gap payoff of sold weekly gap options, and
how much premium uplift would be needed to reflect event/model uncertainty.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import gap_event_lstm as gel


DEFAULT_TRADES_PATH = "outputs/backtest_trades.csv"
DEFAULT_HPO_PREDICTIONS_PATH = "outputs/gap_lstm_hpo/hpo_best_predictions.csv"
DEFAULT_WALK_FORWARD_PREDICTIONS_PATH = "outputs/gap_lstm_walk_forward/walk_forward_predictions.csv"
DEFAULT_OUTPUT_DIR = "outputs/gap_lstm_hedge_backtest"
DEFAULT_HEDGE_HOLD_DAYS = 1.0
DEFAULT_LSTM_SHORT_MAX_FRACTION = 0.5

DEFAULT_LSTM_SIGNAL_CONFIG: Dict[str, Any] = {
    "source": "gap_event_lstm_multi_quantile",
    "objective": "robust_short_trade_pnl",
    "f1": None,
    "precision": None,
    "recall": None,
    "folds": None,
    "sequence_hours": 30,
    "hidden_dim": 64,
    "num_layers": 1,
    "dropout": 0.1,
    "batch_size": 1024,
    "learning_rate": 0.001,
    "weight_decay": 0.001,
    "threshold_mode": "best-short-pnl",
    "decision_threshold": 0.5,
    "target_recall": 0.5,
    "top_rate": 0.2,
    "max_alert_rate": 0.4,
    "loss_type": gel.DEFAULT_LOSS_TYPE,
    "focal_gamma": 1.0,
    "quantiles": tuple(gel.DEFAULT_QUANTILES),
    "short_size_mode": gel.DEFAULT_SHORT_SIZE_MODE,
    "short_min_fraction": gel.DEFAULT_SHORT_MIN_FRACTION,
    "short_max_fraction": DEFAULT_LSTM_SHORT_MAX_FRACTION,
    "short_size_power": gel.DEFAULT_SHORT_SIZE_POWER,
}

MULTI_QUANTILE_COLUMN_PREFIX = "predicted_q"

PREMIUM_COLUMNS = {
    "analytic": "analytic_premium",
    "crr": "crr_premium",
    "empirical": "empirical_premium",
}

POSITION_COLUMNS = [
    "lstm_fold",
    "trade_number",
    "position_number",
    "entry_time",
    "exit_time",
    "event_date",
    "covers_gap_event",
    "event_probability",
    "predicted_event",
    "entry_close",
    "exit_close",
    "hedge_holding_days",
    "hedge_return",
    "label_target_window_return",
    "short_size_fraction",
    "short_notional",
    "short_gross_pnl",
    "short_cost",
    "short_net_pnl",
]


def lstm_walk_forward_out_dir(args: argparse.Namespace) -> Path:
    if args.lstm_out_dir:
        return Path(args.lstm_out_dir)
    return Path(args.out_dir) / "lstm_walk_forward"


def build_lstm_walk_forward_args(args: argparse.Namespace) -> argparse.Namespace:
    config = DEFAULT_LSTM_SIGNAL_CONFIG
    return argparse.Namespace(
        data=args.lstm_data,
        data_source=args.lstm_data_source,
        symbol=args.lstm_symbol,
        interval=args.lstm_interval,
        timestamp_col=args.lstm_timestamp_col,
        open_col=args.lstm_open_col,
        high_col=args.lstm_high_col,
        low_col=args.lstm_low_col,
        close_col=args.lstm_close_col,
        volume_col=args.lstm_volume_col,
        input_timezone=args.lstm_input_timezone,
        market_timezone=args.lstm_market_timezone,
        sequence_hours=args.lstm_sequence_hours,
        event_threshold=args.lstm_event_threshold,
        event_direction=args.lstm_event_direction,
        min_hours_per_day=args.lstm_min_hours_per_day,
        prediction_days=args.lstm_prediction_days,
        horizon_bars=args.lstm_horizon_bars,
        return_mode=args.lstm_return_mode,
        sample_stride_bars=args.lstm_sample_stride_bars,
        train_years=args.lstm_train_years,
        test_months=args.lstm_test_months,
        step_months=args.lstm_step_months,
        max_folds=args.lstm_max_folds,
        min_train_samples=args.lstm_min_train_samples,
        min_val_samples=args.lstm_min_val_samples,
        min_test_samples=args.lstm_min_test_samples,
        train_frac=args.lstm_train_frac,
        val_frac=args.lstm_val_frac,
        hidden_dim=args.lstm_hidden_dim,
        num_layers=args.lstm_num_layers,
        dropout=args.lstm_dropout,
        batch_size=args.lstm_batch_size,
        epochs=args.lstm_epochs,
        patience=args.lstm_patience,
        learning_rate=args.lstm_learning_rate,
        weight_decay=args.lstm_weight_decay,
        grad_clip_norm=args.lstm_grad_clip_norm,
        decision_threshold=args.lstm_decision_threshold,
        threshold_mode=args.lstm_threshold_mode,
        threshold_grid=args.lstm_threshold_grid,
        target_recall=args.lstm_target_recall,
        top_rate=args.lstm_top_rate,
        max_alert_rate=args.lstm_max_alert_rate,
        loss_type=args.lstm_loss_type,
        focal_gamma=args.lstm_focal_gamma,
        quantiles=args.lstm_quantiles,
        short_notional=args.lstm_short_notional,
        short_cost_bps=(
            args.short_cost_bps
            if args.lstm_short_cost_bps is None
            else args.lstm_short_cost_bps
        ),
        short_cooldown_hours=(
            args.cooldown_hours
            if args.lstm_short_cooldown_hours is None
            else args.lstm_short_cooldown_hours
        ),
        short_size_mode=args.lstm_short_size_mode,
        short_min_fraction=args.lstm_short_min_fraction,
        short_max_fraction=args.lstm_short_max_fraction,
        short_size_power=args.lstm_short_size_power,
        short_threshold_min_trades=args.lstm_short_threshold_min_trades,
        short_threshold_min_recall=args.lstm_short_threshold_min_recall,
        hpo_missing_short_trade_penalty=None,
        hpo_missing_event_recall_penalty=None,
        seed=args.lstm_seed,
        device=args.lstm_device,
        verbose_epochs=args.lstm_verbose_epochs,
        out_dir=str(lstm_walk_forward_out_dir(args)),
        signal_config_source=config["source"],
    )


def resolve_predictions_for_hedge(args: argparse.Namespace) -> tuple[Path, Dict[str, Any]]:
    if args.use_existing_predictions:
        predictions_path = Path(args.predictions or default_predictions_path())
        return predictions_path, {
            "trained_lstm_for_hedge": False,
            "prediction_source": str(predictions_path),
            "lstm_walk_forward_output_dir": None,
            "lstm_walk_forward_params": None,
        }

    lstm_args = build_lstm_walk_forward_args(args)
    lstm_out_dir = Path(lstm_args.out_dir)
    print("Training LSTM walk-forward for hedge analysis:", flush=True)
    print(f"  LSTM output: {lstm_out_dir}", flush=True)
    print(
        f"  Config: {DEFAULT_LSTM_SIGNAL_CONFIG['source']} "
        f"(sequence_hours={lstm_args.sequence_hours}, hidden_dim={lstm_args.hidden_dim}, "
        f"threshold_mode={lstm_args.threshold_mode}, loss={lstm_args.loss_type})",
        flush=True,
    )
    gel.walk_forward_command(lstm_args)

    predictions_path = lstm_out_dir / "walk_forward_predictions.csv"
    if not predictions_path.exists():
        raise FileNotFoundError(f"LSTM walk-forward predictions were not written: {predictions_path}")

    prediction_horizon_bars = gel.resolve_prediction_horizon_bars(
        interval=lstm_args.interval,
        prediction_days=lstm_args.prediction_days,
        horizon_bars=lstm_args.horizon_bars,
    )
    return predictions_path, {
        "trained_lstm_for_hedge": True,
        "prediction_source": str(predictions_path),
        "lstm_walk_forward_output_dir": str(lstm_out_dir),
        "lstm_walk_forward_params": gel.walk_forward_params_payload(
            lstm_args,
            prediction_horizon_bars,
        ),
    }


def default_predictions_path() -> str:
    walk_forward_path = Path(DEFAULT_WALK_FORWARD_PREDICTIONS_PATH)
    if walk_forward_path.exists():
        return str(walk_forward_path)

    hpo_path = Path(DEFAULT_HPO_PREDICTIONS_PATH)
    if hpo_path.exists():
        return str(hpo_path)

    return DEFAULT_WALK_FORWARD_PREDICTIONS_PATH


def load_lstm_close_series(args: argparse.Namespace) -> pd.Series:
    lstm_args = build_lstm_walk_forward_args(args)
    prediction_horizon_bars = gel.resolve_prediction_horizon_bars(
        interval=lstm_args.interval,
        prediction_days=lstm_args.prediction_days,
        horizon_bars=lstm_args.horizon_bars,
    )
    data_config = gel.build_data_config_from_args(lstm_args, prediction_horizon_bars)
    ohlcv = gel.load_ohlcv_history(lstm_args.data, data_config)
    return ohlcv["close"].astype(float)


def attach_one_day_hedge_returns(
    predictions: pd.DataFrame,
    close_series: pd.Series,
    hold_days: float = DEFAULT_HEDGE_HOLD_DAYS,
) -> pd.DataFrame:
    if hold_days <= 0:
        raise ValueError("hold_days must be positive.")

    df = predictions.copy()
    close_map = close_series.dropna()
    hold_delta = pd.Timedelta(days=float(hold_days))

    df["hedge_entry_timestamp"] = df["cutoff_timestamp"]
    df["hedge_exit_timestamp"] = df["hedge_entry_timestamp"] + hold_delta

    df["hedge_entry_close"] = df["hedge_entry_timestamp"].map(close_map)
    df["hedge_exit_close"] = df["hedge_exit_timestamp"].map(close_map)
    df["hedge_return"] = df["hedge_exit_close"] / df["hedge_entry_close"] - 1.0
    df["hedge_holding_days"] = float(hold_days)
    return df


def parse_timestamp_series(values: pd.Series, column: str) -> pd.Series:
    parsed = pd.to_datetime(values, utc=True, errors="coerce")
    if parsed.isna().all():
        raise ValueError(f"Column {column!r} could not be parsed as timestamps.")
    return parsed


def parse_bool_series(values: pd.Series) -> pd.Series:
    if values.dtype == bool:
        return values.astype(bool)
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def multi_quantile_columns(frame: pd.DataFrame) -> List[str]:
    return sorted(
        column
        for column in frame.columns
        if str(column).startswith(MULTI_QUANTILE_COLUMN_PREFIX)
    )


def load_lstm_predictions(path: str) -> pd.DataFrame:
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(
            f"LSTM predictions not found: {input_path}. Run gap_event_lstm.py first."
        )

    df = pd.read_csv(input_path)
    required = {
        "cutoff_timestamp",
        "forecast_end_timestamp",
        "event_probability",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"LSTM predictions are missing columns: {sorted(missing)}")

    df = df.copy()
    df["cutoff_timestamp"] = parse_timestamp_series(df["cutoff_timestamp"], "cutoff_timestamp")
    df["forecast_end_timestamp"] = parse_timestamp_series(
        df["forecast_end_timestamp"],
        "forecast_end_timestamp",
    )
    if "event_timestamp" in df.columns:
        df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], utc=True, errors="coerce")
    df["event_probability"] = pd.to_numeric(df["event_probability"], errors="coerce")
    if "target_window_return" in df.columns:
        df["target_window_return"] = pd.to_numeric(df["target_window_return"], errors="coerce")
    else:
        df["target_window_return"] = np.nan
    for diagnostic_col in ["worst_future_return", "event_return", "best_future_return"]:
        if diagnostic_col in df.columns:
            df[diagnostic_col] = pd.to_numeric(df[diagnostic_col], errors="coerce")
    if "cutoff_close" in df.columns:
        df["cutoff_close"] = pd.to_numeric(df["cutoff_close"], errors="coerce")
    else:
        df["cutoff_close"] = np.nan
    for column in multi_quantile_columns(df):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in ["selected_threshold", "short_size_fraction", "short_notional", "short_signal"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(
        subset=[
            "cutoff_timestamp",
            "forecast_end_timestamp",
            "event_probability",
        ]
    ).sort_values("cutoff_timestamp")

    if "predicted_event" not in df.columns:
        if "selected_threshold" in df.columns:
            threshold = pd.to_numeric(df["selected_threshold"], errors="coerce")
            df["predicted_event"] = (df["event_probability"] >= threshold).astype(int)
        else:
            threshold = float(DEFAULT_LSTM_SIGNAL_CONFIG["decision_threshold"])
            df["predicted_event"] = (df["event_probability"] >= threshold).astype(int)
    else:
        df["predicted_event"] = pd.to_numeric(df["predicted_event"], errors="coerce").fillna(0).astype(int)

    if "fold" in df.columns:
        df["fold"] = pd.to_numeric(df["fold"], errors="coerce").astype("Int64")
    else:
        df["fold"] = pd.Series([pd.NA] * len(df), dtype="Int64")

    return df.reset_index(drop=True)


def load_pricing_trades(path: str) -> pd.DataFrame:
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Pricing backtest trades not found: {input_path}. "
            "Run: python gap_option_pricer.py --backtest --r 0 --q 0 --out outputs/backtest_trades.csv"
        )

    df = pd.read_csv(input_path)
    required = {
        "trade_number",
        "sale_date",
        "expiry_date",
        "notional_usdt",
        "realized_gap_payoff",
        "gap_event",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Trades file is missing columns: {sorted(missing)}")

    missing_premiums = [col for col in PREMIUM_COLUMNS.values() if col not in df.columns]
    if missing_premiums:
        raise ValueError(f"Trades file is missing premium columns: {missing_premiums}")

    df = df.copy()
    df["sale_date"] = parse_timestamp_series(df["sale_date"], "sale_date")
    df["expiry_date"] = parse_timestamp_series(df["expiry_date"], "expiry_date")
    df["event_date"] = (
        pd.to_datetime(df["event_date"], utc=True, errors="coerce")
        if "event_date" in df.columns
        else pd.NaT
    )
    df["gap_event"] = parse_bool_series(df["gap_event"])

    numeric_cols = ["notional_usdt", "realized_gap_payoff", *PREMIUM_COLUMNS.values()]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["sale_date", "expiry_date", "notional_usdt", "realized_gap_payoff"])
    return df.sort_values("sale_date").reset_index(drop=True)


def compact_alert_times(alert_times: Sequence[pd.Timestamp], cooldown: pd.Timedelta) -> List[pd.Timestamp]:
    compacted: List[pd.Timestamp] = []
    previous: Optional[pd.Timestamp] = None

    for raw_ts in sorted(pd.Timestamp(ts) for ts in alert_times):
        if previous is None or raw_ts - previous >= cooldown:
            compacted.append(raw_ts)
            previous = raw_ts

    return compacted


def select_short_signal_rows(alerts: pd.DataFrame, cooldown: pd.Timedelta) -> pd.DataFrame:
    if alerts.empty:
        return alerts.copy()

    rows: List[pd.Series] = []
    previous: Optional[pd.Timestamp] = None

    for _, row in alerts.sort_values("cutoff_timestamp").iterrows():
        ts = pd.Timestamp(row["cutoff_timestamp"])
        if previous is None or ts - previous >= cooldown:
            rows.append(row)
            previous = ts

    return pd.DataFrame(rows).reset_index(drop=True) if rows else alerts.iloc[0:0].copy()


def prediction_alert_mask(
    predictions: pd.DataFrame,
    probability_threshold: Optional[float],
) -> pd.Series:
    if probability_threshold is None:
        if "short_signal" in predictions.columns:
            short_signal = pd.to_numeric(predictions["short_signal"], errors="coerce").fillna(0)
            return short_signal.astype(int) == 1
        return predictions["predicted_event"].astype(int) == 1

    return predictions["event_probability"].astype(float) >= float(probability_threshold)


def format_fold_label(value: Any) -> Any:
    if pd.isna(value):
        return "unknown"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return value
    if numeric.is_integer():
        return int(numeric)
    return numeric


def sort_fold_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "lstm_fold" not in frame.columns:
        return frame.reset_index(drop=True)

    result = frame.copy()
    result["_sort_fold"] = pd.to_numeric(result["lstm_fold"], errors="coerce")
    result["_sort_unknown"] = result["_sort_fold"].isna().astype(int)
    result = result.sort_values(["_sort_unknown", "_sort_fold", "lstm_fold"]).drop(
        columns=["_sort_unknown", "_sort_fold"]
    )
    return result.reset_index(drop=True)


def build_prediction_fold_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "lstm_fold",
        "test_window_start",
        "test_window_end",
        "prediction_rows",
        "events",
        "predicted_events",
    ]
    if predictions.empty or "fold" not in predictions.columns:
        return pd.DataFrame(columns=columns)

    df = predictions.copy()
    rows: List[Dict[str, Any]] = []
    for fold, group in df.groupby("fold", dropna=False):
        if "test_window_start" in group.columns:
            window_start = group["test_window_start"].iloc[0]
        else:
            window_start = group["cutoff_timestamp"].min()
        if "test_window_end" in group.columns:
            window_end = group["test_window_end"].iloc[0]
        else:
            window_end = group["cutoff_timestamp"].max()

        rows.append(
            {
                "lstm_fold": format_fold_label(fold),
                "test_window_start": window_start,
                "test_window_end": window_end,
                "prediction_rows": int(len(group)),
                "events": int(group["event"].sum()) if "event" in group.columns else 0,
                "predicted_events": (
                    int(group["predicted_event"].sum()) if "predicted_event" in group.columns else 0
                ),
            }
        )

    return sort_fold_frame(pd.DataFrame(rows, columns=columns))


def uncertainty_score(probability: float) -> float:
    p = min(1.0, max(0.0, float(probability)))
    return float(4.0 * p * (1.0 - p))


def numeric_signal_value(signal: pd.Series, column: str) -> Optional[float]:
    if column not in signal.index:
        return None
    value = pd.to_numeric(pd.Series([signal[column]]), errors="coerce").iloc[0]
    if pd.isna(value) or not math.isfinite(float(value)):
        return None
    return float(value)


def resolve_short_size(
    signal: pd.Series,
    trade_notional: float,
    fallback_fraction: float,
) -> tuple[float, float]:
    fallback_size_fraction = max(0.0, float(fallback_fraction))
    fallback_notional = max(0.0, float(trade_notional) * fallback_size_fraction)

    dynamic_fraction = numeric_signal_value(signal, "short_size_fraction")
    dynamic_notional = numeric_signal_value(signal, "short_notional")

    if dynamic_notional is not None:
        short_notional = max(0.0, dynamic_notional)
        if trade_notional > 0.0:
            return short_notional / float(trade_notional), short_notional
        if dynamic_fraction is not None:
            return max(0.0, dynamic_fraction), short_notional
        return fallback_size_fraction, short_notional

    if dynamic_fraction is not None:
        fraction = max(0.0, dynamic_fraction)
        return fraction, max(0.0, float(trade_notional) * fraction)

    return fallback_size_fraction, fallback_notional


def position_passthrough_columns(predictions: pd.DataFrame) -> List[str]:
    return multi_quantile_columns(predictions)


def position_output_columns(predictions: pd.DataFrame) -> List[str]:
    return POSITION_COLUMNS + [
        column for column in position_passthrough_columns(predictions) if column not in POSITION_COLUMNS
    ]


def evaluate_trade_hedge(
    trade: pd.Series,
    predictions: pd.DataFrame,
    probability_threshold: Optional[float],
    short_cost_bps: float,
    short_notional_fraction: float,
    cooldown_hours: float,
    lstm_risk_premium_bps: float,
    model_uncertainty_premium_bps: float,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    sale_date = pd.Timestamp(trade["sale_date"])
    expiry_date = pd.Timestamp(trade["expiry_date"])
    event_date = pd.Timestamp(trade["event_date"]) if pd.notna(trade["event_date"]) else pd.NaT
    expected_exit_timestamp = (
        predictions["hedge_entry_timestamp"] + pd.Timedelta(days=DEFAULT_HEDGE_HOLD_DAYS)
    )

    window = predictions[
        (predictions["cutoff_timestamp"] >= sale_date)
        & (predictions["cutoff_timestamp"] < expiry_date)
        & (predictions["hedge_exit_timestamp"] == expected_exit_timestamp)
        & (predictions["hedge_exit_timestamp"] <= expiry_date)
        & predictions["hedge_entry_close"].notna()
        & predictions["hedge_exit_close"].notna()
        & predictions["hedge_return"].notna()
    ].copy()

    if window.empty:
        lstm_fold = None
        lstm_fold_count = 0
        lstm_window_start = pd.NaT
        lstm_window_end = pd.NaT
        sale_probability = math.nan
        max_probability = math.nan
        mean_probability = math.nan
        short_signals = window.iloc[0:0].copy()
    else:
        fold_values = (
            window["fold"].dropna().map(format_fold_label).drop_duplicates().tolist()
            if "fold" in window.columns
            else []
        )
        lstm_fold = fold_values[0] if fold_values else None
        lstm_fold_count = len(fold_values)
        lstm_window_start = (
            window["test_window_start"].iloc[0]
            if "test_window_start" in window.columns
            else window["cutoff_timestamp"].min()
        )
        lstm_window_end = (
            window["test_window_end"].iloc[0]
            if "test_window_end" in window.columns
            else window["cutoff_timestamp"].max()
        )
        sale_probability = float(window["event_probability"].iloc[0])
        max_probability = float(window["event_probability"].max())
        mean_probability = float(window["event_probability"].mean())
        alerts = window[prediction_alert_mask(window, probability_threshold)]
        cooldown = pd.Timedelta(hours=float(cooldown_hours))
        short_signals = select_short_signal_rows(alerts, cooldown)

    short_triggered = not short_signals.empty
    first_short_time = (
        pd.Timestamp(short_signals["cutoff_timestamp"].iloc[0]) if short_triggered else pd.NaT
    )
    gap_event = bool(trade["gap_event"])
    realized_payoff = float(trade["realized_gap_payoff"])
    notional = float(trade["notional_usdt"])
    passthrough_columns = position_passthrough_columns(predictions)

    position_rows: List[Dict[str, Any]] = []
    for position_number, (_, signal) in enumerate(short_signals.iterrows(), start=1):
        entry_time = pd.Timestamp(signal["hedge_entry_timestamp"])
        exit_time = pd.Timestamp(signal["hedge_exit_timestamp"])
        hedge_return = float(signal["hedge_return"])
        size_fraction, short_notional = resolve_short_size(
            signal=signal,
            trade_notional=notional,
            fallback_fraction=short_notional_fraction,
        )
        raw_label_target_return = (
            signal["target_window_return"]
            if "target_window_return" in signal.index
            else math.nan
        )
        label_target_return = (
            float(raw_label_target_return)
            if pd.notna(raw_label_target_return)
            else math.nan
        )
        gross_pnl = -short_notional * hedge_return
        cost = short_notional * float(short_cost_bps) / 10_000.0
        net_pnl = gross_pnl - cost
        covers_event = (
            gap_event
            and pd.notna(event_date)
            and entry_time < pd.Timestamp(event_date) <= exit_time
        )

        row = {
            "lstm_fold": (
                int(signal["fold"])
                if "fold" in signal.index and pd.notna(signal["fold"])
                else None
            ),
            "trade_number": int(trade["trade_number"]),
            "position_number": position_number,
            "entry_time": entry_time,
            "exit_time": exit_time,
            "event_date": event_date,
            "covers_gap_event": bool(covers_event),
            "event_probability": float(signal["event_probability"]),
            "predicted_event": int(signal["predicted_event"]),
            "entry_close": float(signal["hedge_entry_close"]),
            "exit_close": float(signal["hedge_exit_close"]),
            "hedge_holding_days": float(signal["hedge_holding_days"]),
            "hedge_return": hedge_return,
            "label_target_window_return": label_target_return,
            "short_size_fraction": size_fraction,
            "short_notional": short_notional,
            "short_gross_pnl": gross_pnl,
            "short_cost": cost,
            "short_net_pnl": net_pnl,
        }
        for column in passthrough_columns:
            row[column] = signal[column] if column in signal.index else np.nan
        position_rows.append(row)

    event_hedged_by_short = any(row["covers_gap_event"] for row in position_rows)
    missed_event = bool(gap_event and not event_hedged_by_short)
    false_short = bool(short_triggered and not event_hedged_by_short)
    total_short_gross_pnl = float(sum(row["short_gross_pnl"] for row in position_rows))
    total_short_cost = float(sum(row["short_cost"] for row in position_rows))
    total_short_net_pnl = float(sum(row["short_net_pnl"] for row in position_rows))
    total_short_notional = float(sum(row["short_notional"] for row in position_rows))

    p_for_premium = 0.0 if math.isnan(sale_probability) else sale_probability
    risk_charge = notional * float(lstm_risk_premium_bps) / 10_000.0 * p_for_premium
    uncertainty_charge = (
        notional
        * float(model_uncertainty_premium_bps)
        / 10_000.0
        * uncertainty_score(p_for_premium)
    )

    metrics = {
        "lstm_fold": lstm_fold,
        "lstm_fold_count": int(lstm_fold_count),
        "lstm_window_start": lstm_window_start,
        "lstm_window_end": lstm_window_end,
        "lstm_predictions_in_life": int(len(window)),
        "lstm_sale_probability": sale_probability,
        "lstm_max_probability": max_probability,
        "lstm_mean_probability": mean_probability,
        "short_signal_count": int(len(short_signals)),
        "short_triggered": short_triggered,
        "first_short_time": first_short_time,
        "event_hedged_by_short": bool(event_hedged_by_short),
        "missed_event": missed_event,
        "false_short": false_short,
        "short_notional_fraction": float(short_notional_fraction),
        "total_short_notional": total_short_notional,
        "total_short_gross_pnl": total_short_gross_pnl,
        "total_short_cost": total_short_cost,
        "total_short_net_pnl": total_short_net_pnl,
        "lstm_risk_premium_charge": risk_charge,
        "model_uncertainty_premium_charge": uncertainty_charge,
        "lstm_total_premium_charge": risk_charge + uncertainty_charge,
    }
    return metrics, position_rows


def build_hedge_backtest(
    trades: pd.DataFrame,
    predictions: pd.DataFrame,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    position_rows: List[Dict[str, Any]] = []

    for _, trade in trades.iterrows():
        hedge, positions = evaluate_trade_hedge(
            trade=trade,
            predictions=predictions,
            probability_threshold=args.probability_threshold,
            short_cost_bps=args.short_cost_bps,
            short_notional_fraction=args.short_notional_fraction,
            cooldown_hours=args.cooldown_hours,
            lstm_risk_premium_bps=args.lstm_risk_premium_bps,
            model_uncertainty_premium_bps=args.model_uncertainty_premium_bps,
        )
        position_rows.extend(positions)
        row: Dict[str, Any] = {
            "trade_number": int(trade["trade_number"]),
            "sale_date": trade["sale_date"],
            "expiry_date": trade["expiry_date"],
            "event_date": trade["event_date"],
            "gap_event": bool(trade["gap_event"]),
            "notional_usdt": float(trade["notional_usdt"]),
            "realized_gap_payoff": float(trade["realized_gap_payoff"]),
        }
        row.update(hedge)

        for method, premium_col in PREMIUM_COLUMNS.items():
            premium = float(trade[premium_col])
            adjusted_premium = premium + float(row["lstm_total_premium_charge"])
            row[f"{method}_base_premium"] = premium
            row[f"{method}_adjusted_premium"] = adjusted_premium
            row[f"{method}_seller_pnl_no_hedge"] = premium - float(row["realized_gap_payoff"])
            row[f"{method}_seller_pnl_hedged"] = (
                premium
                - float(row["realized_gap_payoff"])
                + float(row["total_short_net_pnl"])
            )
            row[f"{method}_seller_pnl_adjusted_hedged"] = (
                adjusted_premium
                - float(row["realized_gap_payoff"])
                + float(row["total_short_net_pnl"])
            )

        rows.append(row)

    hedge_trades = pd.DataFrame(rows)
    output_position_columns = position_output_columns(predictions)
    hedge_positions = pd.DataFrame(position_rows)
    if hedge_positions.empty:
        hedge_positions = pd.DataFrame(columns=output_position_columns)
    else:
        for column in output_position_columns:
            if column not in hedge_positions.columns:
                hedge_positions[column] = np.nan
        hedge_positions = hedge_positions.loc[:, output_position_columns]
    prediction_fold_summary = build_prediction_fold_summary(predictions)
    summary = build_summary(hedge_trades)
    fold_short_pnl = build_fold_short_pnl_summary(hedge_positions, prediction_fold_summary)
    fold_trader_pnl = build_fold_trader_pnl_summary(hedge_trades, prediction_fold_summary)
    validate_pnl_consistency(summary, fold_short_pnl, fold_trader_pnl)

    return {
        "trades": hedge_trades,
        "positions": hedge_positions,
        "predictions": predictions,
        "summary": summary,
        "fold_short_pnl": fold_short_pnl,
        "fold_trader_pnl": fold_trader_pnl,
    }


def safe_ratio(numerator: float, denominator: float) -> Optional[float]:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def format_log_amount(value: float) -> str:
    return f"{float(value):,.2f}".replace(",", "'")


def require_close_enough(label: str, left: float, right: float, tolerance: float = 1e-6) -> None:
    if not math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=float(tolerance)):
        raise ValueError(f"{label} mismatch: aggregate={left:.10f}, fold_sum={right:.10f}")


def validate_pnl_consistency(
    summary: pd.DataFrame,
    fold_short_pnl: pd.DataFrame,
    fold_trader_pnl: pd.DataFrame,
) -> None:
    if summary.empty:
        return

    aggregate_short_net = float(summary["total_short_net_pnl"].iloc[0])
    fold_short_net = (
        0.0
        if fold_short_pnl.empty
        else float(fold_short_pnl["total_short_net_pnl"].sum())
    )
    fold_trader_short_net = (
        0.0
        if fold_trader_pnl.empty
        else float(fold_trader_pnl["total_short_net_pnl"].sum())
    )

    require_close_enough("short net PnL by short fold", aggregate_short_net, fold_short_net)
    require_close_enough("short net PnL by trader fold", aggregate_short_net, fold_trader_short_net)

    if fold_trader_pnl.empty:
        return

    for method in PREMIUM_COLUMNS:
        summary_row = summary.loc[summary["method"] == method]
        if summary_row.empty:
            continue

        for suffix in [
            "seller_pnl_no_hedge",
            "seller_pnl_hedged",
            "seller_pnl_adjusted_hedged",
        ]:
            column = f"{method}_{suffix}"
            require_close_enough(
                f"{column} by trader fold",
                float(summary_row[suffix].iloc[0]),
                float(fold_trader_pnl[column].sum()),
            )


def build_summary(hedge_trades: pd.DataFrame) -> pd.DataFrame:
    gap_events = int(hedge_trades["gap_event"].sum())
    shorted_trades = int(hedge_trades["short_triggered"].sum())
    event_hedges = int(hedge_trades["event_hedged_by_short"].sum())
    missed_events = int(hedge_trades["missed_event"].sum())
    false_shorts = int(hedge_trades["false_short"].sum())
    total_realized_payoff = float(hedge_trades["realized_gap_payoff"].sum())
    total_short_gross_pnl = float(hedge_trades["total_short_gross_pnl"].sum())
    total_short_cost = float(hedge_trades["total_short_cost"].sum())
    total_short_net_pnl = float(hedge_trades["total_short_net_pnl"].sum())
    total_short_notional = float(hedge_trades["total_short_notional"].sum())
    total_lstm_charge = float(hedge_trades["lstm_total_premium_charge"].sum())

    rows: List[Dict[str, Any]] = []

    for method in PREMIUM_COLUMNS:
        no_hedge = float(hedge_trades[f"{method}_seller_pnl_no_hedge"].sum())
        hedged = float(hedge_trades[f"{method}_seller_pnl_hedged"].sum())
        adjusted_hedged = float(hedge_trades[f"{method}_seller_pnl_adjusted_hedged"].sum())
        base_premium = float(hedge_trades[f"{method}_base_premium"].sum())
        adjusted_premium = float(hedge_trades[f"{method}_adjusted_premium"].sum())

        rows.append(
            {
                "method": method,
                "trades": int(len(hedge_trades)),
                "gap_events": gap_events,
                "shorted_trades": shorted_trades,
                "event_hedges": event_hedges,
                "missed_events": missed_events,
                "false_shorts": false_shorts,
                "event_recall": safe_ratio(event_hedges, gap_events),
                "short_precision": safe_ratio(event_hedges, shorted_trades),
                "total_base_premium": base_premium,
                "total_lstm_premium_charge": total_lstm_charge,
                "total_adjusted_premium": adjusted_premium,
                "total_realized_gap_payoff": total_realized_payoff,
                "total_short_notional": total_short_notional,
                "total_short_gross_pnl": total_short_gross_pnl,
                "total_short_cost": total_short_cost,
                "total_short_net_pnl": total_short_net_pnl,
                "seller_pnl_no_hedge": no_hedge,
                "seller_pnl_hedged": hedged,
                "seller_pnl_adjusted_hedged": adjusted_hedged,
                "hedge_pnl_improvement": hedged - no_hedge,
                "adjusted_hedge_pnl_improvement": adjusted_hedged - no_hedge,
                "average_sale_probability": float(hedge_trades["lstm_sale_probability"].mean()),
                "average_max_probability": float(hedge_trades["lstm_max_probability"].mean()),
                "average_short_net_pnl": float(hedge_trades["total_short_net_pnl"].mean()),
            }
        )

    return pd.DataFrame(rows)


def build_fold_short_pnl_summary(
    positions: pd.DataFrame,
    prediction_folds: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    columns = [
        "lstm_fold",
        "test_window_start",
        "test_window_end",
        "prediction_rows",
        "events",
        "predicted_events",
        "short_positions",
        "trades_with_shorts",
        "covered_gap_events",
        "winning_shorts",
        "win_rate",
        "total_short_notional",
        "total_short_gross_pnl",
        "total_short_cost",
        "total_short_net_pnl",
        "average_event_probability",
        "average_hedge_return",
        "average_label_target_window_return",
    ]

    base = (
        prediction_folds.copy()
        if prediction_folds is not None and not prediction_folds.empty
        else pd.DataFrame(columns=columns[:6])
    )
    base_by_fold = {row["lstm_fold"]: row.to_dict() for _, row in base.iterrows()}

    rows_by_fold: Dict[Any, Dict[str, Any]] = {
        fold: {
            **payload,
            "short_positions": 0,
            "trades_with_shorts": 0,
            "covered_gap_events": 0,
            "winning_shorts": 0,
            "win_rate": None,
            "total_short_notional": 0.0,
            "total_short_gross_pnl": 0.0,
            "total_short_cost": 0.0,
            "total_short_net_pnl": 0.0,
            "average_event_probability": None,
            "average_hedge_return": None,
            "average_label_target_window_return": None,
        }
        for fold, payload in base_by_fold.items()
    }

    if not positions.empty:
        df = positions.copy()
        df["short_is_winner"] = df["short_net_pnl"] > 0.0

        for fold, group in df.groupby("lstm_fold", dropna=False):
            fold_label = format_fold_label(fold)
            total_net = float(group["short_net_pnl"].sum())
            payload = rows_by_fold.get(
                fold_label,
                {
                    "lstm_fold": fold_label,
                    "test_window_start": None,
                    "test_window_end": None,
                    "prediction_rows": 0,
                    "events": 0,
                    "predicted_events": 0,
                },
            )
            payload.update(
                {
                    "short_positions": int(len(group)),
                    "trades_with_shorts": int(group["trade_number"].nunique()),
                    "covered_gap_events": int(group["covers_gap_event"].sum()),
                    "winning_shorts": int(group["short_is_winner"].sum()),
                    "win_rate": float(group["short_is_winner"].mean()),
                    "total_short_notional": float(group["short_notional"].sum()),
                    "total_short_gross_pnl": float(group["short_gross_pnl"].sum()),
                    "total_short_cost": float(group["short_cost"].sum()),
                    "total_short_net_pnl": total_net,
                    "average_event_probability": float(group["event_probability"].mean()),
                    "average_hedge_return": float(group["hedge_return"].mean()),
                    "average_label_target_window_return": float(
                        group["label_target_window_return"].mean()
                    ),
                }
            )
            rows_by_fold[fold_label] = payload

    summary = pd.DataFrame(list(rows_by_fold.values()), columns=columns)
    return sort_fold_frame(summary)


def build_fold_trader_pnl_summary(
    hedge_trades: pd.DataFrame,
    prediction_folds: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    base_columns = [
        "lstm_fold",
        "test_window_start",
        "test_window_end",
        "prediction_rows",
        "events",
        "predicted_events",
        "trades",
        "gap_events",
        "shorted_trades",
        "event_hedges",
        "missed_events",
        "short_positions",
        "total_short_gross_pnl",
        "total_short_cost",
        "total_short_net_pnl",
    ]
    method_columns: List[str] = []
    for method in PREMIUM_COLUMNS:
        method_columns.extend(
            [
                f"{method}_seller_pnl_no_hedge",
                f"{method}_seller_pnl_hedged",
                f"{method}_seller_pnl_adjusted_hedged",
            ]
        )
    columns = base_columns + method_columns

    base = (
        prediction_folds.copy()
        if prediction_folds is not None and not prediction_folds.empty
        else pd.DataFrame(columns=base_columns[:6])
    )
    rows_by_fold: Dict[Any, Dict[str, Any]] = {}
    for _, row in base.iterrows():
        fold = row["lstm_fold"]
        rows_by_fold[fold] = {
            **row.to_dict(),
            "trades": 0,
            "gap_events": 0,
            "shorted_trades": 0,
            "event_hedges": 0,
            "missed_events": 0,
            "short_positions": 0,
            "total_short_gross_pnl": 0.0,
            "total_short_cost": 0.0,
            "total_short_net_pnl": 0.0,
            **{col: 0.0 for col in method_columns},
        }

    if not hedge_trades.empty:
        df = hedge_trades.copy()
        df["lstm_fold"] = df["lstm_fold"].map(format_fold_label)
        for fold, group in df.groupby("lstm_fold", dropna=False):
            fold_label = format_fold_label(fold)
            payload = rows_by_fold.get(
                fold_label,
                {
                    "lstm_fold": fold_label,
                    "test_window_start": None,
                    "test_window_end": None,
                    "prediction_rows": 0,
                    "events": 0,
                    "predicted_events": 0,
                    **{col: 0.0 for col in method_columns},
                },
            )
            payload.update(
                {
                    "trades": int(len(group)),
                    "gap_events": int(group["gap_event"].sum()),
                    "shorted_trades": int(group["short_triggered"].sum()),
                    "event_hedges": int(group["event_hedged_by_short"].sum()),
                    "missed_events": int(group["missed_event"].sum()),
                    "short_positions": int(group["short_signal_count"].sum()),
                    "total_short_gross_pnl": float(group["total_short_gross_pnl"].sum()),
                    "total_short_cost": float(group["total_short_cost"].sum()),
                    "total_short_net_pnl": float(group["total_short_net_pnl"].sum()),
                }
            )
            for method in PREMIUM_COLUMNS:
                payload[f"{method}_seller_pnl_no_hedge"] = float(
                    group[f"{method}_seller_pnl_no_hedge"].sum()
                )
                payload[f"{method}_seller_pnl_hedged"] = float(
                    group[f"{method}_seller_pnl_hedged"].sum()
                )
                payload[f"{method}_seller_pnl_adjusted_hedged"] = float(
                    group[f"{method}_seller_pnl_adjusted_hedged"].sum()
                )
            rows_by_fold[fold_label] = payload

    summary = pd.DataFrame(list(rows_by_fold.values()), columns=columns)
    return sort_fold_frame(summary)


def write_outputs(results: Dict[str, Any], out_dir: str) -> Dict[str, Path]:
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trades_path = output_dir / "gap_lstm_hedge_trades.csv"
    positions_path = output_dir / "gap_lstm_short_positions.csv"
    predictions_path = output_dir / "gap_lstm_hedge_predictions.csv"
    fold_short_pnl_path = output_dir / "gap_lstm_short_pnl_by_fold.csv"
    fold_trader_pnl_path = output_dir / "gap_lstm_trader_pnl_by_fold.csv"
    summary_path = output_dir / "gap_lstm_hedge_summary.csv"
    metrics_path = output_dir / "gap_lstm_hedge_metrics.json"

    results["trades"].to_csv(trades_path, index=False)
    results["positions"].to_csv(positions_path, index=False)
    results["predictions"].to_csv(predictions_path, index=False)
    results["fold_short_pnl"].to_csv(fold_short_pnl_path, index=False)
    results["fold_trader_pnl"].to_csv(fold_trader_pnl_path, index=False)
    results["summary"].to_csv(summary_path, index=False)

    payload = {
        "metadata": results.get("metadata", {}),
        "lstm_signal_config": DEFAULT_LSTM_SIGNAL_CONFIG,
        "summary": results["summary"].to_dict(orient="records"),
        "short_pnl_by_fold": results["fold_short_pnl"].to_dict(orient="records"),
        "trader_pnl_by_fold": results["fold_trader_pnl"].to_dict(orient="records"),
    }
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    return {
        "trades": trades_path,
        "positions": positions_path,
        "predictions": predictions_path,
        "fold_short_pnl": fold_short_pnl_path,
        "fold_trader_pnl": fold_trader_pnl_path,
        "summary": summary_path,
        "metrics": metrics_path,
    }


def print_summary(
    summary: pd.DataFrame,
    fold_short_pnl: pd.DataFrame,
    fold_trader_pnl: pd.DataFrame,
    paths: Dict[str, Path],
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    print("LSTM hedge backtest completed:", flush=True)
    config = DEFAULT_LSTM_SIGNAL_CONFIG
    metric_bits = []
    for name in ["f1", "precision", "recall"]:
        value = config.get(name)
        if value is not None:
            metric_bits.append(f"{name.upper()}={float(value):.4f}")
    metric_text = ", ".join(metric_bits)
    if metric_text:
        metric_text = f"{metric_text}, "
    print(
        "  LSTM signal config: "
        f"{config['source']} "
        f"({metric_text}threshold_mode={config['threshold_mode']}, "
        f"loss={config['loss_type']})",
        flush=True,
    )
    if metadata:
        mode = "trained in hedge backtest" if metadata.get("trained_lstm_for_hedge") else "existing predictions"
        print(f"  Prediction source: {metadata.get('prediction_source')} ({mode})", flush=True)

    for _, row in summary.iterrows():
        event_recall = row["event_recall"]
        short_precision = row["short_precision"]
        print(
            f"  {row['method']}: "
            f"pnl_no_hedge={format_log_amount(row['seller_pnl_no_hedge'])}, "
            f"pnl_hedged={format_log_amount(row['seller_pnl_hedged'])}, "
            f"pnl_adjusted_hedged={format_log_amount(row['seller_pnl_adjusted_hedged'])}, "
            f"short_net_pnl={format_log_amount(row['total_short_net_pnl'])}, "
            f"event_recall={event_recall if event_recall is not None else 'n/a'}, "
            f"short_precision={short_precision if short_precision is not None else 'n/a'}",
            flush=True,
        )

    if not fold_trader_pnl.empty:
        print("\nTrader PnL by LSTM fold:", flush=True)
        display_cols = [
            "lstm_fold",
            "trades",
            "gap_events",
            "short_positions",
            "total_short_net_pnl",
            "analytic_seller_pnl_hedged",
            "crr_seller_pnl_hedged",
            "empirical_seller_pnl_hedged",
        ]
        printable = fold_trader_pnl.loc[:, display_cols].copy()
        for col in [
            "total_short_net_pnl",
            "analytic_seller_pnl_hedged",
            "crr_seller_pnl_hedged",
            "empirical_seller_pnl_hedged",
        ]:
            printable[col] = printable[col].map(format_log_amount)
        print(printable.to_string(index=False), flush=True)

    if fold_short_pnl.empty:
        print("\nLSTM-triggered short hedge PnL by fold: no LSTM folds.", flush=True)
    else:
        total_gross = float(fold_short_pnl["total_short_gross_pnl"].sum())
        total_cost = float(fold_short_pnl["total_short_cost"].sum())
        total_net = float(fold_short_pnl["total_short_net_pnl"].sum())
        print("\nLSTM-triggered short hedge PnL:", flush=True)
        print(f"  Gross PnL: {format_log_amount(total_gross)}", flush=True)
        print(f"  Costs:     {format_log_amount(total_cost)}", flush=True)
        print(f"  Net PnL:   {format_log_amount(total_net)}", flush=True)
        print("\nLSTM-triggered short hedge PnL by fold:", flush=True)
        display_cols = [
            "lstm_fold",
            "short_positions",
            "trades_with_shorts",
            "covered_gap_events",
            "total_short_gross_pnl",
            "total_short_cost",
            "total_short_net_pnl",
        ]
        printable = fold_short_pnl.loc[:, display_cols].copy()
        for col in ["total_short_gross_pnl", "total_short_cost", "total_short_net_pnl"]:
            printable[col] = printable[col].map(format_log_amount)
        print(printable.to_string(index=False), flush=True)

    print(f"  Trades:  {paths['trades']}", flush=True)
    print(f"  Shorts:  {paths['positions']}", flush=True)
    print(f"  Preds:   {paths['predictions']}", flush=True)
    print(f"  Short PnL by fold:  {paths['fold_short_pnl']}", flush=True)
    print(f"  Trader PnL by fold: {paths['fold_trader_pnl']}", flush=True)
    print(f"  Summary: {paths['summary']}", flush=True)
    print(f"  Metrics: {paths['metrics']}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tests LSTM event predictions as a hedge signal for sold gap options."
    )
    parser.add_argument("--run-tests", action="store_true")
    parser.add_argument("--trades", default=DEFAULT_TRADES_PATH)
    parser.add_argument(
        "--use-existing-predictions",
        action="store_true",
        help=(
            "Do not train an LSTM in this script. Instead load --predictions, "
            "or the default external HPO/walk-forward predictions if omitted."
        ),
    )
    parser.add_argument(
        "--predictions",
        default=None,
        help="Existing LSTM prediction CSV. Only used with --use-existing-predictions.",
    )
    parser.add_argument("--out-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--probability-threshold",
        type=float,
        default=None,
        help="If set, hedge alerts use event_probability >= threshold. Default: use predicted_event.",
    )
    parser.add_argument(
        "--short-cost-bps",
        "--hedge-cost-bps",
        type=float,
        default=10.0,
        help="Round-trip cost per short position in basis points of short notional. Default: 10 bps.",
    )
    parser.add_argument(
        "--short-notional-fraction",
        type=float,
        default=1.0,
        help="Short notional as fraction of sold option notional. Default: 1.0.",
    )
    parser.add_argument(
        "--cooldown-hours",
        type=float,
        default=24.0,
        help="Minimum time between alert episodes. Default: 24 hours.",
    )
    parser.add_argument(
        "--lstm-risk-premium-bps",
        type=float,
        default=0.0,
        help="Optional premium charge at p=1, scaled by sale-time LSTM probability.",
    )
    parser.add_argument(
        "--model-uncertainty-premium-bps",
        type=float,
        default=0.0,
        help="Optional premium charge at maximum model uncertainty, scaled by 4*p*(1-p).",
    )

    lstm_group = parser.add_argument_group(
        "LSTM walk-forward training",
        "Defaults train a fresh MultiQuantile walk-forward model set for this hedge analysis.",
    )
    lstm_group.add_argument("--lstm-data", default=gel.DEFAULT_DB)
    lstm_group.add_argument("--lstm-data-source", choices=["auto", "csv", "sqlite"], default="auto")
    lstm_group.add_argument("--lstm-symbol", default=gel.DEFAULT_SYMBOL)
    lstm_group.add_argument("--lstm-interval", default=gel.DEFAULT_INTERVAL)
    lstm_group.add_argument("--lstm-timestamp-col", default="timestamp")
    lstm_group.add_argument("--lstm-open-col", default="open")
    lstm_group.add_argument("--lstm-high-col", default="high")
    lstm_group.add_argument("--lstm-low-col", default="low")
    lstm_group.add_argument("--lstm-close-col", default="close")
    lstm_group.add_argument("--lstm-volume-col", default="volume")
    lstm_group.add_argument("--lstm-input-timezone", default="UTC")
    lstm_group.add_argument("--lstm-market-timezone", default="UTC")
    lstm_group.add_argument("--lstm-out-dir", default=None)
    lstm_group.add_argument(
        "--lstm-sequence-hours",
        "--lstm-sequence-bars",
        dest="lstm_sequence_hours",
        type=int,
        default=int(DEFAULT_LSTM_SIGNAL_CONFIG["sequence_hours"]),
    )
    lstm_group.add_argument("--lstm-event-threshold", type=float, default=gel.DEFAULT_EVENT_THRESHOLD)
    lstm_group.add_argument("--lstm-event-direction", choices=["down", "up"], default="down")
    lstm_group.add_argument("--lstm-min-hours-per-day", type=int, default=gel.DEFAULT_MIN_INTRADAY_BARS_PER_DAY)
    lstm_group.add_argument("--lstm-prediction-days", type=float, default=gel.DEFAULT_PREDICTION_DAYS)
    lstm_group.add_argument("--lstm-horizon-bars", type=int, default=None)
    lstm_group.add_argument("--lstm-return-mode", choices=["cumulative", "step"], default=gel.DEFAULT_RETURN_MODE)
    lstm_group.add_argument("--lstm-sample-stride-bars", type=int, default=gel.DEFAULT_SAMPLE_STRIDE_BARS)
    lstm_group.add_argument("--lstm-train-years", type=int, default=gel.DEFAULT_WALK_FORWARD_TRAIN_YEARS)
    lstm_group.add_argument("--lstm-test-months", type=int, default=gel.DEFAULT_WALK_FORWARD_TEST_MONTHS)
    lstm_group.add_argument("--lstm-step-months", type=int, default=gel.DEFAULT_WALK_FORWARD_STEP_MONTHS)
    lstm_group.add_argument("--lstm-max-folds", type=int, default=None)
    lstm_group.add_argument("--lstm-min-train-samples", type=int, default=500)
    lstm_group.add_argument("--lstm-min-val-samples", type=int, default=100)
    lstm_group.add_argument("--lstm-min-test-samples", type=int, default=50)
    lstm_group.add_argument("--lstm-train-frac", type=float, default=0.70)
    lstm_group.add_argument("--lstm-val-frac", type=float, default=0.15)
    lstm_group.add_argument("--lstm-hidden-dim", type=int, default=int(DEFAULT_LSTM_SIGNAL_CONFIG["hidden_dim"]))
    lstm_group.add_argument("--lstm-num-layers", type=int, default=int(DEFAULT_LSTM_SIGNAL_CONFIG["num_layers"]))
    lstm_group.add_argument("--lstm-dropout", type=float, default=float(DEFAULT_LSTM_SIGNAL_CONFIG["dropout"]))
    lstm_group.add_argument("--lstm-batch-size", type=int, default=int(DEFAULT_LSTM_SIGNAL_CONFIG["batch_size"]))
    lstm_group.add_argument("--lstm-epochs", type=int, default=10)
    lstm_group.add_argument("--lstm-patience", type=int, default=4)
    lstm_group.add_argument("--lstm-learning-rate", type=float, default=float(DEFAULT_LSTM_SIGNAL_CONFIG["learning_rate"]))
    lstm_group.add_argument("--lstm-weight-decay", type=float, default=float(DEFAULT_LSTM_SIGNAL_CONFIG["weight_decay"]))
    lstm_group.add_argument("--lstm-grad-clip-norm", type=float, default=1.0)
    lstm_group.add_argument(
        "--lstm-decision-threshold",
        type=float,
        default=float(DEFAULT_LSTM_SIGNAL_CONFIG["decision_threshold"]),
    )
    lstm_group.add_argument(
        "--lstm-threshold-mode",
        choices=["fixed", "best-f1", "best-f2", "target-recall", "top-rate", "best-short-pnl"],
        default=str(DEFAULT_LSTM_SIGNAL_CONFIG["threshold_mode"]),
    )
    lstm_group.add_argument("--lstm-threshold-grid", default=None)
    lstm_group.add_argument("--lstm-target-recall", type=float, default=float(DEFAULT_LSTM_SIGNAL_CONFIG["target_recall"]))
    lstm_group.add_argument("--lstm-top-rate", type=float, default=float(DEFAULT_LSTM_SIGNAL_CONFIG["top_rate"]))
    lstm_group.add_argument("--lstm-max-alert-rate", type=float, default=float(DEFAULT_LSTM_SIGNAL_CONFIG["max_alert_rate"]))
    lstm_group.add_argument(
        "--lstm-loss-type",
        choices=["weighted-bce", "focal", "multi-quantile"],
        default=str(DEFAULT_LSTM_SIGNAL_CONFIG["loss_type"]),
    )
    lstm_group.add_argument("--lstm-focal-gamma", type=float, default=float(DEFAULT_LSTM_SIGNAL_CONFIG["focal_gamma"]))
    lstm_group.add_argument(
        "--lstm-quantiles",
        default=",".join(f"{value:g}" for value in gel.DEFAULT_QUANTILES),
        help="Comma-separated return quantiles passed to gap_event_lstm.py for multi-quantile loss.",
    )
    lstm_group.add_argument("--lstm-short-notional", type=float, default=gel.DEFAULT_SHORT_NOTIONAL)
    lstm_group.add_argument(
        "--lstm-short-cost-bps",
        type=float,
        default=None,
        help="Short cost used inside gap_event_lstm threshold selection. Default: --short-cost-bps.",
    )
    lstm_group.add_argument(
        "--lstm-short-cooldown-hours",
        type=float,
        default=None,
        help="Short cooldown used inside gap_event_lstm threshold selection. Default: --cooldown-hours.",
    )
    lstm_group.add_argument(
        "--lstm-short-size-mode",
        choices=["lopez-de-prado", "linear", "convex", "sqrt"],
        default=str(DEFAULT_LSTM_SIGNAL_CONFIG["short_size_mode"]),
    )
    lstm_group.add_argument(
        "--lstm-short-min-fraction",
        type=float,
        default=float(DEFAULT_LSTM_SIGNAL_CONFIG["short_min_fraction"]),
    )
    lstm_group.add_argument(
        "--lstm-short-max-fraction",
        type=float,
        default=float(DEFAULT_LSTM_SIGNAL_CONFIG["short_max_fraction"]),
    )
    lstm_group.add_argument(
        "--lstm-short-size-power",
        type=float,
        default=float(DEFAULT_LSTM_SIGNAL_CONFIG["short_size_power"]),
    )
    lstm_group.add_argument(
        "--lstm-short-threshold-min-trades",
        type=float,
        default=gel.DEFAULT_SHORT_THRESHOLD_MIN_TRADES,
    )
    lstm_group.add_argument("--lstm-short-threshold-min-recall", type=float, default=None)
    lstm_group.add_argument("--lstm-seed", type=int, default=42)
    lstm_group.add_argument("--lstm-device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    lstm_group.add_argument("--lstm-verbose-epochs", action="store_true")
    return parser


def hedge_backtest_command(args: argparse.Namespace) -> None:
    if args.short_cost_bps < 0:
        raise ValueError("--short-cost-bps must be non-negative.")
    if args.short_notional_fraction < 0:
        raise ValueError("--short-notional-fraction must be non-negative.")
    if args.cooldown_hours < 0:
        raise ValueError("--cooldown-hours must be non-negative.")
    if args.probability_threshold is not None and not 0.0 <= args.probability_threshold <= 1.0:
        raise ValueError("--probability-threshold must be in [0, 1].")
    if args.lstm_short_notional < 0:
        raise ValueError("--lstm-short-notional must be non-negative.")
    if args.lstm_short_cost_bps is not None and args.lstm_short_cost_bps < 0:
        raise ValueError("--lstm-short-cost-bps must be non-negative.")
    if args.lstm_short_cooldown_hours is not None and args.lstm_short_cooldown_hours < 0:
        raise ValueError("--lstm-short-cooldown-hours must be non-negative.")
    if args.lstm_short_min_fraction < 0 or args.lstm_short_max_fraction < 0:
        raise ValueError("--lstm-short-*-fraction must be non-negative.")
    if args.lstm_short_max_fraction < args.lstm_short_min_fraction:
        raise ValueError("--lstm-short-max-fraction must be >= --lstm-short-min-fraction.")
    if args.lstm_short_size_power <= 0:
        raise ValueError("--lstm-short-size-power must be positive.")

    trades = load_pricing_trades(args.trades)
    predictions_path, metadata = resolve_predictions_for_hedge(args)
    predictions = load_lstm_predictions(str(predictions_path))
    close_series = load_lstm_close_series(args)
    predictions = attach_one_day_hedge_returns(predictions, close_series)
    metadata["hedge_holding_days"] = DEFAULT_HEDGE_HOLD_DAYS
    metadata["hedge_execution"] = (
        "Short entry at signal cutoff close, fixed exit after one calendar day at the actual close."
    )
    results = build_hedge_backtest(trades=trades, predictions=predictions, args=args)
    results["metadata"] = metadata
    paths = write_outputs(results, args.out_dir)
    print_summary(
        results["summary"],
        results["fold_short_pnl"],
        results["fold_trader_pnl"],
        paths,
        metadata,
    )


class GapLstmHedgeBacktestTests(unittest.TestCase):
    def test_fold_pnl_summary_keeps_zero_short_folds(self) -> None:
        prediction_folds = pd.DataFrame(
            {
                "lstm_fold": [1, 2],
                "test_window_start": ["2024-01-01", "2024-02-01"],
                "test_window_end": ["2024-02-01", "2024-03-01"],
                "prediction_rows": [10, 10],
                "events": [1, 0],
                "predicted_events": [2, 0],
            }
        )
        positions = pd.DataFrame(
            {
                "lstm_fold": [1],
                "trade_number": [1],
                "covers_gap_event": [True],
                "short_net_pnl": [1000.0],
                "short_gross_pnl": [1100.0],
                "short_cost": [100.0],
                "short_notional": [100000.0],
                "event_probability": [0.7],
                "hedge_return": [-0.011],
                "label_target_window_return": [-0.02],
            }
        )

        summary = build_fold_short_pnl_summary(positions, prediction_folds)

        self.assertEqual(summary["lstm_fold"].tolist(), [1, 2])
        self.assertEqual(summary.loc[summary["lstm_fold"] == 2, "short_positions"].iloc[0], 0)
        self.assertAlmostEqual(
            summary.loc[summary["lstm_fold"] == 2, "total_short_net_pnl"].iloc[0],
            0.0,
        )

    def test_fold_trader_pnl_summary_aggregates_methods(self) -> None:
        prediction_folds = pd.DataFrame(
            {
                "lstm_fold": [1],
                "test_window_start": ["2024-01-01"],
                "test_window_end": ["2024-02-01"],
                "prediction_rows": [10],
                "events": [1],
                "predicted_events": [1],
            }
        )
        hedge_trades = pd.DataFrame(
            {
                "lstm_fold": [1, 1],
                "gap_event": [True, False],
                "short_triggered": [True, False],
                "event_hedged_by_short": [True, False],
                "missed_event": [False, False],
                "short_signal_count": [1, 0],
                "total_short_gross_pnl": [1100.0, 0.0],
                "total_short_cost": [100.0, 0.0],
                "total_short_net_pnl": [1000.0, 0.0],
                "analytic_seller_pnl_no_hedge": [-500.0, 50.0],
                "analytic_seller_pnl_hedged": [500.0, 50.0],
                "analytic_seller_pnl_adjusted_hedged": [500.0, 50.0],
                "crr_seller_pnl_no_hedge": [-500.0, 60.0],
                "crr_seller_pnl_hedged": [500.0, 60.0],
                "crr_seller_pnl_adjusted_hedged": [500.0, 60.0],
                "empirical_seller_pnl_no_hedge": [-400.0, 70.0],
                "empirical_seller_pnl_hedged": [600.0, 70.0],
                "empirical_seller_pnl_adjusted_hedged": [600.0, 70.0],
            }
        )

        summary = build_fold_trader_pnl_summary(hedge_trades, prediction_folds)

        self.assertEqual(int(summary.loc[0, "trades"]), 2)
        self.assertEqual(int(summary.loc[0, "short_positions"]), 1)
        self.assertAlmostEqual(summary.loc[0, "total_short_net_pnl"], 1000.0)
        self.assertAlmostEqual(summary.loc[0, "analytic_seller_pnl_hedged"], 550.0)

    def test_format_log_amount_uses_apostrophe_thousands_separator(self) -> None:
        self.assertEqual(format_log_amount(-19897.49), "-19'897.49")
        self.assertEqual(format_log_amount(1234567.8), "1'234'567.80")

    def test_default_lstm_walk_forward_args_use_multi_quantile_config(self) -> None:
        args = build_arg_parser().parse_args([])
        lstm_args = build_lstm_walk_forward_args(args)

        self.assertFalse(args.use_existing_predictions)
        self.assertEqual(lstm_args.out_dir, str(Path(DEFAULT_OUTPUT_DIR) / "lstm_walk_forward"))
        self.assertAlmostEqual(args.lstm_event_threshold, 0.045)
        self.assertAlmostEqual(lstm_args.event_threshold, gel.DEFAULT_EVENT_THRESHOLD)
        self.assertEqual(lstm_args.sequence_hours, 30)
        self.assertEqual(lstm_args.hidden_dim, 64)
        self.assertEqual(lstm_args.num_layers, 1)
        self.assertEqual(lstm_args.batch_size, 1024)
        self.assertEqual(lstm_args.threshold_mode, "best-short-pnl")
        self.assertEqual(lstm_args.loss_type, "multi-quantile")
        self.assertEqual(gel.parse_quantile_levels(lstm_args.quantiles), gel.DEFAULT_QUANTILES)
        self.assertEqual(lstm_args.short_size_mode, "lopez-de-prado")
        self.assertAlmostEqual(lstm_args.short_min_fraction, 0.0)
        self.assertAlmostEqual(lstm_args.short_max_fraction, 0.5)

    def test_prediction_without_signal_uses_default_decision_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "predictions.csv"
            pd.DataFrame(
                {
                    "cutoff_timestamp": ["2024-01-01 00:00Z", "2024-01-01 04:00Z"],
                    "forecast_end_timestamp": ["2024-01-02 00:00Z", "2024-01-02 04:00Z"],
                    "event_probability": [0.4, 0.6],
                    "target_window_return": [-0.01, -0.04],
                }
            ).to_csv(path, index=False)

            loaded = load_lstm_predictions(str(path))

        self.assertEqual(loaded["predicted_event"].tolist(), [0, 1])

    def test_multi_quantile_prediction_columns_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "predictions.csv"
            pd.DataFrame(
                {
                    "cutoff_timestamp": ["2024-01-01 00:00Z"],
                    "forecast_end_timestamp": ["2024-01-02 00:00Z"],
                    "event_probability": [0.8],
                    "predicted_event": [1],
                    "predicted_q010": [-0.08],
                    "predicted_q025": [-0.06],
                    "predicted_q050": [-0.03],
                    "target_window_return": [-0.10],
                }
            ).to_csv(path, index=False)

            loaded = load_lstm_predictions(str(path))

        self.assertIn("predicted_q010", loaded.columns)
        self.assertIn("predicted_q025", loaded.columns)
        self.assertAlmostEqual(float(loaded["predicted_q010"].iloc[0]), -0.08)

    def test_multi_quantile_columns_survive_positions_and_prediction_outputs(self) -> None:
        trades = pd.DataFrame(
            {
                "trade_number": [1],
                "sale_date": pd.to_datetime(["2024-01-01 00:00Z"], utc=True),
                "expiry_date": pd.to_datetime(["2024-01-08 00:00Z"], utc=True),
                "event_date": [pd.NaT],
                "gap_event": [False],
                "notional_usdt": [1_000_000.0],
                "realized_gap_payoff": [0.0],
                "analytic_premium": [10_000.0],
                "crr_premium": [9_000.0],
                "empirical_premium": [8_000.0],
            }
        )
        predictions = pd.DataFrame(
            {
                "fold": pd.Series([1], dtype="Int64"),
                "test_window_start": ["2024-01-01 00:00:00+00:00"],
                "test_window_end": ["2024-02-01 00:00:00+00:00"],
                "cutoff_timestamp": pd.to_datetime(["2024-01-02 00:00Z"], utc=True),
                "forecast_end_timestamp": pd.to_datetime(["2024-01-03 00:00Z"], utc=True),
                "hedge_entry_timestamp": pd.to_datetime(["2024-01-02 00:00Z"], utc=True),
                "hedge_exit_timestamp": pd.to_datetime(["2024-01-03 00:00Z"], utc=True),
                "event_probability": [0.8],
                "event": [0],
                "predicted_event": [1],
                "hedge_entry_close": [100.0],
                "hedge_exit_close": [98.0],
                "hedge_holding_days": [1.0],
                "hedge_return": [-0.02],
                "target_window_return": [-0.10],
                "predicted_q010": [-0.08],
                "predicted_q025": [-0.06],
            }
        )
        args = argparse.Namespace(
            probability_threshold=None,
            short_cost_bps=0.0,
            short_notional_fraction=1.0,
            cooldown_hours=24.0,
            lstm_risk_premium_bps=0.0,
            model_uncertainty_premium_bps=0.0,
        )

        results = build_hedge_backtest(trades=trades, predictions=predictions, args=args)

        self.assertIn("predicted_q010", results["positions"].columns)
        self.assertIn("predicted_q010", results["predictions"].columns)
        self.assertAlmostEqual(float(results["positions"]["predicted_q010"].iloc[0]), -0.08)

    def test_attach_one_day_hedge_returns_uses_exit_close(self) -> None:
        predictions = pd.DataFrame(
            {
                "cutoff_timestamp": pd.to_datetime(["2024-01-01 00:00Z"], utc=True),
                "forecast_end_timestamp": pd.to_datetime(["2024-01-02 00:00Z"], utc=True),
                "event_probability": [0.8],
                "predicted_event": [1],
                "cutoff_close": [999.0],
                "target_window_return": [-0.10],
            }
        )
        closes = pd.Series(
            [100.0, 102.0],
            index=pd.to_datetime(["2024-01-01 00:00Z", "2024-01-02 00:00Z"], utc=True),
        )

        enriched = attach_one_day_hedge_returns(predictions, closes)

        self.assertEqual(enriched["hedge_exit_timestamp"].iloc[0], pd.Timestamp("2024-01-02", tz="UTC"))
        self.assertAlmostEqual(float(enriched["hedge_entry_close"].iloc[0]), 100.0)
        self.assertAlmostEqual(float(enriched["hedge_return"].iloc[0]), 0.02)

    def test_exit_must_be_exactly_one_calendar_day_after_entry(self) -> None:
        trade = pd.Series(
            {
                "trade_number": 1,
                "sale_date": pd.Timestamp("2024-01-01", tz="UTC"),
                "expiry_date": pd.Timestamp("2024-01-08", tz="UTC"),
                "event_date": pd.NaT,
                "gap_event": False,
                "notional_usdt": 1_000_000.0,
                "realized_gap_payoff": 0.0,
            }
        )
        predictions = pd.DataFrame(
            {
                "cutoff_timestamp": pd.to_datetime(["2024-01-02 00:00Z"], utc=True),
                "forecast_end_timestamp": pd.to_datetime(["2024-01-03 00:00Z"], utc=True),
                "hedge_entry_timestamp": pd.to_datetime(["2024-01-02 00:00Z"], utc=True),
                "hedge_exit_timestamp": pd.to_datetime(["2024-01-03 04:00Z"], utc=True),
                "event_probability": [0.9],
                "predicted_event": [1],
                "hedge_entry_close": [100.0],
                "hedge_exit_close": [90.0],
                "hedge_holding_days": [1.0],
                "hedge_return": [-0.10],
                "target_window_return": [-0.10],
            }
        )

        result, positions = evaluate_trade_hedge(
            trade=trade,
            predictions=predictions,
            probability_threshold=None,
            short_cost_bps=10.0,
            short_notional_fraction=1.0,
            cooldown_hours=24.0,
            lstm_risk_premium_bps=0.0,
            model_uncertainty_premium_bps=0.0,
        )

        self.assertFalse(result["short_triggered"])
        self.assertEqual(len(positions), 0)

    def test_compact_alert_times(self) -> None:
        times = pd.to_datetime(
            ["2024-01-01 00:00Z", "2024-01-01 04:00Z", "2024-01-02 02:00Z"],
            utc=True,
        )
        compacted = compact_alert_times(times, pd.Timedelta(hours=24))
        self.assertEqual(len(compacted), 2)

    def test_lstm_alert_opens_profitable_short_on_down_move(self) -> None:
        trade = pd.Series(
            {
                "trade_number": 1,
                "sale_date": pd.Timestamp("2024-01-01", tz="UTC"),
                "expiry_date": pd.Timestamp("2024-01-08", tz="UTC"),
                "event_date": pd.Timestamp("2024-01-04", tz="UTC"),
                "gap_event": True,
                "notional_usdt": 1_000_000.0,
                "realized_gap_payoff": 100_000.0,
            }
        )
        predictions = pd.DataFrame(
            {
                "cutoff_timestamp": pd.to_datetime(["2024-01-03 00:00Z"], utc=True),
                "forecast_end_timestamp": pd.to_datetime(["2024-01-04 00:00Z"], utc=True),
                "hedge_entry_timestamp": pd.to_datetime(["2024-01-03 00:00Z"], utc=True),
                "hedge_exit_timestamp": pd.to_datetime(["2024-01-04 00:00Z"], utc=True),
                "event_probability": [0.8],
                "predicted_event": [1],
                "cutoff_close": [100.0],
                "hedge_entry_close": [100.0],
                "hedge_exit_close": [95.0],
                "hedge_holding_days": [1.0],
                "hedge_return": [-0.05],
                "target_window_return": [-0.20],
            }
        )
        result, positions = evaluate_trade_hedge(
            trade=trade,
            predictions=predictions,
            probability_threshold=None,
            short_cost_bps=10.0,
            short_notional_fraction=0.5,
            cooldown_hours=24.0,
            lstm_risk_premium_bps=0.0,
            model_uncertainty_premium_bps=0.0,
        )
        self.assertTrue(result["event_hedged_by_short"])
        self.assertEqual(len(positions), 1)
        self.assertAlmostEqual(result["total_short_gross_pnl"], 25_000.0)
        self.assertAlmostEqual(result["total_short_cost"], 500.0)
        self.assertAlmostEqual(result["total_short_net_pnl"], 24_500.0)

    def test_short_pnl_ignores_oracle_target_window_return(self) -> None:
        trade = pd.Series(
            {
                "trade_number": 1,
                "sale_date": pd.Timestamp("2024-01-01", tz="UTC"),
                "expiry_date": pd.Timestamp("2024-01-08", tz="UTC"),
                "event_date": pd.NaT,
                "gap_event": False,
                "notional_usdt": 1_000_000.0,
                "realized_gap_payoff": 0.0,
            }
        )
        predictions = pd.DataFrame(
            {
                "cutoff_timestamp": pd.to_datetime(["2024-01-03 00:00Z"], utc=True),
                "forecast_end_timestamp": pd.to_datetime(["2024-01-04 00:00Z"], utc=True),
                "hedge_entry_timestamp": pd.to_datetime(["2024-01-03 00:00Z"], utc=True),
                "hedge_exit_timestamp": pd.to_datetime(["2024-01-04 00:00Z"], utc=True),
                "event_probability": [0.8],
                "predicted_event": [1],
                "cutoff_close": [100.0],
                "hedge_entry_close": [100.0],
                "hedge_exit_close": [102.0],
                "hedge_holding_days": [1.0],
                "hedge_return": [0.02],
                "target_window_return": [-0.10],
            }
        )

        result, positions = evaluate_trade_hedge(
            trade=trade,
            predictions=predictions,
            probability_threshold=None,
            short_cost_bps=10.0,
            short_notional_fraction=1.0,
            cooldown_hours=24.0,
            lstm_risk_premium_bps=0.0,
            model_uncertainty_premium_bps=0.0,
        )

        self.assertEqual(len(positions), 1)
        self.assertAlmostEqual(result["total_short_gross_pnl"], -20_000.0)
        self.assertAlmostEqual(result["total_short_net_pnl"], -21_000.0)

    def test_dynamic_short_size_fraction_halves_full_notional_pnl(self) -> None:
        trade = pd.Series(
            {
                "trade_number": 1,
                "sale_date": pd.Timestamp("2024-01-01", tz="UTC"),
                "expiry_date": pd.Timestamp("2024-01-08", tz="UTC"),
                "event_date": pd.NaT,
                "gap_event": False,
                "notional_usdt": 1_000_000.0,
                "realized_gap_payoff": 0.0,
            }
        )
        predictions = pd.DataFrame(
            {
                "cutoff_timestamp": pd.to_datetime(["2024-01-03 00:00Z"], utc=True),
                "forecast_end_timestamp": pd.to_datetime(["2024-01-04 00:00Z"], utc=True),
                "hedge_entry_timestamp": pd.to_datetime(["2024-01-03 00:00Z"], utc=True),
                "hedge_exit_timestamp": pd.to_datetime(["2024-01-04 00:00Z"], utc=True),
                "event_probability": [0.8],
                "predicted_event": [1],
                "hedge_entry_close": [100.0],
                "hedge_exit_close": [102.0],
                "hedge_holding_days": [1.0],
                "hedge_return": [0.02],
                "target_window_return": [-0.10],
                "short_size_fraction": [0.5],
            }
        )

        result, positions = evaluate_trade_hedge(
            trade=trade,
            predictions=predictions,
            probability_threshold=None,
            short_cost_bps=0.0,
            short_notional_fraction=1.0,
            cooldown_hours=24.0,
            lstm_risk_premium_bps=0.0,
            model_uncertainty_premium_bps=0.0,
        )

        self.assertEqual(len(positions), 1)
        self.assertAlmostEqual(positions[0]["short_size_fraction"], 0.5)
        self.assertAlmostEqual(positions[0]["short_notional"], 500_000.0)
        self.assertAlmostEqual(result["total_short_net_pnl"], -10_000.0)

    def test_signal_after_option_expiry_is_discarded(self) -> None:
        trade = pd.Series(
            {
                "trade_number": 1,
                "sale_date": pd.Timestamp("2024-01-01", tz="UTC"),
                "expiry_date": pd.Timestamp("2024-01-04", tz="UTC"),
                "event_date": pd.NaT,
                "gap_event": False,
                "notional_usdt": 1_000_000.0,
                "realized_gap_payoff": 0.0,
            }
        )
        predictions = pd.DataFrame(
            {
                "cutoff_timestamp": pd.to_datetime(["2024-01-03 12:00Z"], utc=True),
                "forecast_end_timestamp": pd.to_datetime(["2024-01-04 12:00Z"], utc=True),
                "hedge_entry_timestamp": pd.to_datetime(["2024-01-03 12:00Z"], utc=True),
                "hedge_exit_timestamp": pd.to_datetime(["2024-01-04 12:00Z"], utc=True),
                "event_probability": [0.9],
                "predicted_event": [1],
                "hedge_entry_close": [100.0],
                "hedge_exit_close": [90.0],
                "hedge_holding_days": [1.0],
                "hedge_return": [-0.10],
                "target_window_return": [-0.10],
            }
        )

        result, positions = evaluate_trade_hedge(
            trade=trade,
            predictions=predictions,
            probability_threshold=None,
            short_cost_bps=10.0,
            short_notional_fraction=1.0,
            cooldown_hours=24.0,
            lstm_risk_premium_bps=0.0,
            model_uncertainty_premium_bps=0.0,
        )

        self.assertFalse(result["short_triggered"])
        self.assertEqual(len(positions), 0)
        self.assertAlmostEqual(result["total_short_net_pnl"], 0.0)

    def test_fold_pnl_sums_match_aggregate_pnl(self) -> None:
        trades = pd.DataFrame(
            {
                "trade_number": [1],
                "sale_date": pd.to_datetime(["2024-01-01 00:00Z"], utc=True),
                "expiry_date": pd.to_datetime(["2024-01-08 00:00Z"], utc=True),
                "event_date": [pd.NaT],
                "gap_event": [False],
                "notional_usdt": [1_000_000.0],
                "realized_gap_payoff": [0.0],
                "analytic_premium": [10_000.0],
                "crr_premium": [9_000.0],
                "empirical_premium": [8_000.0],
            }
        )
        predictions = pd.DataFrame(
            {
                "fold": pd.Series([1], dtype="Int64"),
                "test_window_start": ["2024-01-01 00:00:00+00:00"],
                "test_window_end": ["2024-02-01 00:00:00+00:00"],
                "cutoff_timestamp": pd.to_datetime(["2024-01-02 00:00Z"], utc=True),
                "forecast_end_timestamp": pd.to_datetime(["2024-01-03 00:00Z"], utc=True),
                "hedge_entry_timestamp": pd.to_datetime(["2024-01-02 00:00Z"], utc=True),
                "hedge_exit_timestamp": pd.to_datetime(["2024-01-03 00:00Z"], utc=True),
                "event_probability": [0.8],
                "event": [0],
                "predicted_event": [1],
                "hedge_entry_close": [100.0],
                "hedge_exit_close": [102.0],
                "hedge_holding_days": [1.0],
                "hedge_return": [0.02],
                "target_window_return": [-0.10],
            }
        )
        args = argparse.Namespace(
            probability_threshold=None,
            short_cost_bps=10.0,
            short_notional_fraction=1.0,
            cooldown_hours=24.0,
            lstm_risk_premium_bps=0.0,
            model_uncertainty_premium_bps=0.0,
        )

        results = build_hedge_backtest(trades=trades, predictions=predictions, args=args)
        aggregate_short_pnl = float(results["summary"]["total_short_net_pnl"].iloc[0])

        self.assertAlmostEqual(
            aggregate_short_pnl,
            float(results["fold_short_pnl"]["total_short_net_pnl"].sum()),
        )
        self.assertAlmostEqual(
            aggregate_short_pnl,
            float(results["fold_trader_pnl"]["total_short_net_pnl"].sum()),
        )
        self.assertAlmostEqual(
            float(results["summary"].loc[results["summary"]["method"] == "analytic", "seller_pnl_hedged"].iloc[0]),
            float(results["fold_trader_pnl"]["analytic_seller_pnl_hedged"].sum()),
        )


def run_tests() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GapLstmHedgeBacktestTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.run_tests:
        raise SystemExit(run_tests())

    try:
        hedge_backtest_command(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()


# Example:
#
# python gap_lstm_hedge_backtest.py
#
# The default run trains fresh LSTM walk-forward folds for this hedge analysis
# in outputs/gap_lstm_hedge_backtest/lstm_walk_forward and then uses those
# predictions for the short-hedge PnL calculation.
#
# Reuse an existing prediction file instead:
#
# python gap_lstm_hedge_backtest.py --use-existing-predictions
#
# Use a probability threshold instead of predicted_event:
#
# python gap_lstm_hedge_backtest.py --probability-threshold 0.30
#
# Change short size and short trading cost:
#
# python gap_lstm_hedge_backtest.py \
#   --short-notional-fraction 0.5 \
#   --short-cost-bps 10
#
# Add explicit LSTM risk and uncertainty premium charges:
#
# python gap_lstm_hedge_backtest.py \
#   --lstm-risk-premium-bps 50 \
#   --model-uncertainty-premium-bps 25
