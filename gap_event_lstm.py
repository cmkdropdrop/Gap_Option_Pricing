#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
gap_event_lstm.py

Lokales LSTM-Modell zur kurzfristigen Gap-Event-Prognose auf Basis lokaler
OHLCV-Daten. Im Repo nutzt das Skript per Default die SQLite-Datenbank
BTCUSDT_4h_ohlcv.sqlite mit BTCUSDT-4h-Kerzen.

Standard-Event:
    event = 1, falls in den nächsten prediction_horizon_bars der Return vom
    Forecast-Cutoff zu einem Zukunfts-Close <= -event_threshold ist.

Beispiel mit event_threshold=0.03:
    event = 1, falls BTCUSDT in den nächsten 6 4h-Bars mindestens 3% unter den
    Cutoff-Close fällt.

Wichtig:
- Die Zielvariable ist bewusst kein Wochen-Optionspreis und kein Pricing-Proxy.
- Die Input-Sequenz besteht aus den letzten sequence_hours OHLCV-Feature-Zeilen
  bis inklusive Forecast-Cutoff.
- Informationen aus dem Prognosehorizont werden nur als Trainingslabel verwendet,
  nie als Input-Feature. Splits werden um den Prognosehorizont gepurged.
- Keine externen Daten-Downloads.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import sqlite3
import sys
import tempfile
import unittest
import warnings
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import optuna
except ImportError:
    optuna = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:
    raise ImportError(
        "Dieses Skript benötigt PyTorch. Installiere es z.B. mit: pip install torch"
    ) from exc

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        brier_score_loss,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:
    raise ImportError(
        "Dieses Skript benötigt scikit-learn. Installiere es z.B. mit: pip install scikit-learn"
    ) from exc


EventDirection = Literal["down", "up"]
DeviceLike = Literal["auto", "cpu", "cuda", "mps"]
DataSourceType = Literal["auto", "csv", "sqlite"]
ReturnMode = Literal["cumulative", "step"]
ThresholdMode = Literal["fixed", "best-f1", "best-f2", "target-recall", "top-rate"]
LossType = Literal["weighted-bce", "focal"]

DEFAULT_DB = str(Path(__file__).resolve().with_name("BTCUSDT_4h_ohlcv.sqlite"))
DEFAULT_SYMBOL = "BTCUSDT"
DEFAULT_INTERVAL = "4h"
DEFAULT_SEQUENCE_BARS = 42
DEFAULT_MIN_INTRADAY_BARS_PER_DAY = 6
DEFAULT_OUTPUT_DIR = "outputs/gap_lstm_artifacts"
DEFAULT_EVENT_THRESHOLD = 0.03
DEFAULT_PREDICTION_DAYS = 1.0
DEFAULT_SAMPLE_STRIDE_BARS = 1
DEFAULT_RETURN_MODE: ReturnMode = "cumulative"
DEFAULT_THRESHOLD_MODE: ThresholdMode = "best-f2"
DEFAULT_TARGET_RECALL = 0.50
DEFAULT_TOP_RATE = 0.10
DEFAULT_MAX_ALERT_RATE = 0.30
DEFAULT_LOSS_TYPE: LossType = "focal"
DEFAULT_FOCAL_GAMMA = 2.0
DEFAULT_WALK_FORWARD_OUTPUT_DIR = "outputs/gap_lstm_walk_forward"
DEFAULT_WALK_FORWARD_TRAIN_YEARS = 2
DEFAULT_WALK_FORWARD_TEST_MONTHS = 1
DEFAULT_WALK_FORWARD_STEP_MONTHS = 1
DEFAULT_HPO_OUTPUT_DIR = "outputs/gap_lstm_hpo"
DEFAULT_HPO_TRIALS = 50
DEFAULT_HPO_SEED = 42


@dataclass(frozen=True)
class DataConfig:
    timestamp_col: str
    open_col: str
    high_col: str
    low_col: str
    close_col: str
    volume_col: str
    input_timezone: str
    market_timezone: str
    sequence_hours: int
    event_threshold: float
    event_direction: EventDirection
    min_hours_per_day: int
    data_source: DataSourceType = "auto"
    symbol: str = DEFAULT_SYMBOL
    interval: str = DEFAULT_INTERVAL
    prediction_days: float = DEFAULT_PREDICTION_DAYS
    prediction_horizon_bars: int = 6
    sample_stride_bars: int = DEFAULT_SAMPLE_STRIDE_BARS
    return_mode: ReturnMode = DEFAULT_RETURN_MODE


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int
    hidden_dim: int
    num_layers: int
    dropout: float


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int
    epochs: int
    patience: int
    learning_rate: float
    weight_decay: float
    grad_clip_norm: float
    train_frac: float
    val_frac: float
    decision_threshold: float
    seed: int
    device: DeviceLike
    verbose_epochs: bool
    loss_type: LossType
    focal_gamma: float


class GapSequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.ndim != 3:
            raise ValueError("X muss die Form (samples, sequence_hours, features) haben.")
        if y.ndim != 1:
            raise ValueError("y muss eindimensional sein.")
        if len(X) != len(y):
            raise ValueError("X und y müssen gleich viele Samples enthalten.")

        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


class GapEventLSTM(nn.Module):
    """
    LSTM-Klassifikator für kurzfristige Forward-Gap-Events.

    Output:
        Logit für event=1.
        Die Wahrscheinlichkeit ist sigmoid(logit), optional Platt-kalibriert.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        if config.input_dim <= 0:
            raise ValueError("input_dim muss strikt positiv sein.")
        if config.hidden_dim <= 0:
            raise ValueError("hidden_dim muss strikt positiv sein.")
        if config.num_layers <= 0:
            raise ValueError("num_layers muss strikt positiv sein.")
        if not 0.0 <= config.dropout < 1.0:
            raise ValueError("dropout muss im Intervall [0, 1) liegen.")

        lstm_dropout = config.dropout if config.num_layers > 1 else 0.0

        self.lstm = nn.LSTM(
            input_size=config.input_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=False,
        )

        self.layer_norm = nn.LayerNorm(config.hidden_dim)

        self.head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("Input muss die Form (batch, sequence_hours, features) haben.")

        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]
        last_hidden = self.layer_norm(last_hidden)
        logits = self.head(last_hidden).squeeze(-1)
        return logits


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def resolve_device(device: DeviceLike) -> torch.device:
    if device == "cpu":
        return torch.device("cpu")

    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("device='cuda' wurde gewählt, aber CUDA ist nicht verfügbar.")
        return torch.device("cuda")

    if device == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("device='mps' wurde gewählt, aber MPS ist nicht verfügbar.")
        return torch.device("mps")

    if device != "auto":
        raise ValueError("device muss 'auto', 'cpu', 'cuda' oder 'mps' sein.")

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def _resolve_existing_column(df: pd.DataFrame, preferred: str, fallback: Optional[str] = None) -> str:
    if preferred in df.columns:
        return preferred

    if fallback and fallback in df.columns:
        return fallback

    available = ", ".join(map(str, df.columns))

    if fallback:
        raise ValueError(
            f"Weder Spalte '{preferred}' noch Fallback-Spalte '{fallback}' gefunden. "
            f"Vorhandene Spalten: {available}"
        )

    raise ValueError(f"Spalte '{preferred}' nicht gefunden. Vorhandene Spalten: {available}")


def parse_timestamp_series(
    series: pd.Series,
    input_timezone: str,
    market_timezone: str,
) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")

    if parsed.isna().any():
        bad_count = int(parsed.isna().sum())
        raise ValueError(f"{bad_count} Zeitstempel konnten nicht geparst werden.")

    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        localized = parsed.dt.tz_convert(market_timezone)
    else:
        localized = parsed.dt.tz_localize(
            input_timezone,
            ambiguous="NaT",
            nonexistent="shift_forward",
        ).dt.tz_convert(market_timezone)

    if localized.isna().any():
        bad_count = int(localized.isna().sum())
        raise ValueError(
            f"{bad_count} Zeitstempel konnten wegen Zeitzonen-Ambiguitäten nicht lokalisiert werden. "
            "Setze --input-timezone passend zur CSV."
        )

    return localized


def _resolve_data_source(path: str, data_source: DataSourceType) -> Literal["csv", "sqlite"]:
    if data_source in {"csv", "sqlite"}:
        return data_source

    if data_source != "auto":
        raise ValueError("data_source muss 'auto', 'csv' oder 'sqlite' sein.")

    suffix = Path(path).suffix.lower()

    if suffix in {".sqlite", ".sqlite3", ".db"}:
        return "sqlite"

    return "csv"


def _interval_to_timedelta(interval: str) -> Optional[pd.Timedelta]:
    value = str(interval).strip().lower()

    if len(value) < 2:
        return None

    unit = value[-1]
    amount_text = value[:-1]

    try:
        amount = float(amount_text)
    except ValueError:
        return None

    if amount <= 0:
        return None

    if unit == "m":
        return pd.Timedelta(minutes=amount)
    if unit == "h":
        return pd.Timedelta(hours=amount)
    if unit == "d":
        return pd.Timedelta(days=amount)

    return None


def bars_per_day_from_interval(interval: str) -> int:
    delta = _interval_to_timedelta(interval)

    if delta is None or delta <= pd.Timedelta(0):
        raise ValueError(
            "Aus --interval konnte keine Bar-Dauer abgeleitet werden. "
            "Setze --horizon-bars explizit oder verwende z.B. 4h."
        )

    bars = pd.Timedelta(days=1) / delta
    rounded = int(round(float(bars)))

    if rounded <= 0 or abs(float(bars) - rounded) > 1e-9:
        raise ValueError(
            f"--interval={interval!r} passt nicht ganzzahlig in einen Tag. "
            "Setze --horizon-bars explizit."
        )

    return rounded


def resolve_prediction_horizon_bars(
    interval: str,
    prediction_days: float,
    horizon_bars: Optional[int],
) -> int:
    if horizon_bars is not None:
        if horizon_bars <= 0:
            raise ValueError("--horizon-bars muss strikt positiv sein.")
        return int(horizon_bars)

    if prediction_days <= 0:
        raise ValueError("--prediction-days muss strikt positiv sein.")

    bars = float(prediction_days) * float(bars_per_day_from_interval(interval))
    rounded = int(round(bars))

    if rounded <= 0 or abs(bars - rounded) > 1e-9:
        raise ValueError(
            "--prediction-days ergibt keine ganzzahlige Anzahl Bars. "
            "Setze --horizon-bars explizit."
        )

    return rounded


def _finalize_ohlcv_frame(df: pd.DataFrame, source_label: str, config: DataConfig) -> pd.DataFrame:
    df = df.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.sort_values("timestamp", ascending=True).drop_duplicates("timestamp", keep="last")
    df = df.set_index("timestamp")

    if df.empty:
        raise ValueError(f"{source_label} enthaelt nach Bereinigung keine gueltigen Zeilen.")

    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("open, high, low und close muessen strikt positiv sein.")

    if (df["volume"] < 0).any():
        raise ValueError("volume darf nicht negativ sein.")

    if (df["high"] < df[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("Ungueltige OHLCV-Daten: high ist kleiner als open/close/low.")

    if (df["low"] > df[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("Ungueltige OHLCV-Daten: low ist groesser als open/close/high.")

    expected = _interval_to_timedelta(config.interval)

    if expected is not None and len(df) >= 3:
        median_delta = df.index.to_series().diff().dropna().median()
        tolerance = expected / 4

        if abs(median_delta - expected) > tolerance:
            warnings.warn(
                f"Die Daten wirken nicht wie {config.interval}-Daten. Median-Zeitabstand: {median_delta}. "
                "Das Skript interpretiert jede Zeile trotzdem als eine Bar.",
                RuntimeWarning,
                stacklevel=2,
            )

    return df


def _load_ohlcv_from_csv(path: str, config: DataConfig) -> pd.DataFrame:
    csv_path = Path(path)

    if not csv_path.exists():
        raise FileNotFoundError(f"OHLCV-CSV existiert nicht: {path}")

    df_raw = pd.read_csv(csv_path)

    if df_raw.empty:
        raise ValueError("OHLCV-CSV ist leer.")

    timestamp_col = _resolve_existing_column(df_raw, config.timestamp_col, fallback="date")

    required = [
        config.open_col,
        config.high_col,
        config.low_col,
        config.close_col,
        config.volume_col,
    ]

    missing = [col for col in required if col not in df_raw.columns]

    if missing:
        available = ", ".join(map(str, df_raw.columns))
        raise ValueError(f"Fehlende OHLCV-Spalten: {missing}. Vorhandene Spalten: {available}")

    timestamps = parse_timestamp_series(
        df_raw[timestamp_col],
        input_timezone=config.input_timezone,
        market_timezone=config.market_timezone,
    )

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": pd.to_numeric(df_raw[config.open_col], errors="coerce"),
            "high": pd.to_numeric(df_raw[config.high_col], errors="coerce"),
            "low": pd.to_numeric(df_raw[config.low_col], errors="coerce"),
            "close": pd.to_numeric(df_raw[config.close_col], errors="coerce"),
            "volume": pd.to_numeric(df_raw[config.volume_col], errors="coerce"),
        }
    )

    return _finalize_ohlcv_frame(df, "OHLCV-CSV", config)


def _load_ohlcv_from_sqlite(path: str, config: DataConfig) -> pd.DataFrame:
    db_path = Path(path)

    if not db_path.exists():
        raise FileNotFoundError(f"SQLite-Datenbank existiert nicht: {path}")

    if not config.symbol:
        raise ValueError("symbol darf nicht leer sein.")

    if not config.interval:
        raise ValueError("interval darf nicht leer sein.")

    query = """
        SELECT open_time, open, high, low, close, COALESCE(volume, 0.0) AS volume
        FROM ohlcv
        WHERE symbol = ? AND interval = ?
        ORDER BY open_time ASC
    """

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(db_path)
        df_raw = pd.read_sql_query(query, conn, params=(config.symbol, config.interval))
    except Exception as exc:
        raise ValueError(f"SQLite-Datenbank konnte nicht gelesen werden: {path}") from exc
    finally:
        if conn is not None:
            conn.close()

    if df_raw.empty:
        raise ValueError(
            f"Keine OHLCV-Daten fuer symbol={config.symbol!r} und interval={config.interval!r} gefunden."
        )

    open_time = pd.to_numeric(df_raw["open_time"], errors="coerce")
    timestamps = pd.to_datetime(open_time, unit="ms", utc=True, errors="coerce")

    if timestamps.isna().any():
        bad_count = int(timestamps.isna().sum())
        raise ValueError(f"{bad_count} SQLite-Zeitstempel konnten nicht geparst werden.")

    df = pd.DataFrame(
        {
            "timestamp": timestamps.dt.tz_convert(config.market_timezone),
            "open": pd.to_numeric(df_raw["open"], errors="coerce"),
            "high": pd.to_numeric(df_raw["high"], errors="coerce"),
            "low": pd.to_numeric(df_raw["low"], errors="coerce"),
            "close": pd.to_numeric(df_raw["close"], errors="coerce"),
            "volume": pd.to_numeric(df_raw["volume"], errors="coerce"),
        }
    )

    return _finalize_ohlcv_frame(df, "SQLite-OHLCV-Daten", config)


def load_ohlcv_history(path: str, config: DataConfig) -> pd.DataFrame:
    """
    Laedt lokale OHLCV-Daten aus der Repo-SQLite-Datenbank oder aus einer CSV.

    SQLite-Default:
        Tabelle ohlcv mit open_time, open, high, low, close, volume sowie
        symbol und interval. open_time wird als UTC-Millisekunden interpretiert.

    CSV-Fallback:
        timestamp/date, open, high, low, close, volume.
    """
    if not path:
        raise ValueError("Pfad zur OHLCV-Datenquelle fehlt.")

    source = _resolve_data_source(path, config.data_source)

    if source == "sqlite":
        return _load_ohlcv_from_sqlite(path, config)

    return _load_ohlcv_from_csv(path, config)


def make_bar_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Erstellt stationäre Features aus Intraday-OHLCV-Daten.
    Alle rollierenden Features verwenden nur aktuelle oder vergangene Bars.
    """
    out = df.copy()

    out["log_return_1bar"] = np.log(out["close"] / out["close"].shift(1))
    out["negative_log_return_1bar"] = out["log_return_1bar"].clip(upper=0.0)
    out["open_gap_log_return"] = np.log(out["open"] / out["close"].shift(1))
    out["close_open_log_return"] = np.log(out["close"] / out["open"])
    out["high_low_log_range"] = np.log(out["high"] / out["low"])
    out["close_high_position"] = (out["close"] - out["low"]) / (
        out["high"] - out["low"]
    ).replace(0, np.nan)
    out["log_volume"] = np.log1p(out["volume"])

    windows = [6, 18, 42, 126]

    for window in windows:
        min_periods = max(3, min(window, window // 3))

        out[f"return_mean_{window}bar"] = (
            out["log_return_1bar"].rolling(window, min_periods=min_periods).mean()
        )
        out[f"return_std_{window}bar"] = (
            out["log_return_1bar"].rolling(window, min_periods=min_periods).std(ddof=0)
        )
        out[f"downside_std_{window}bar"] = (
            out["negative_log_return_1bar"].rolling(window, min_periods=min_periods).std(ddof=0)
        )
        out[f"return_min_{window}bar"] = (
            out["log_return_1bar"].rolling(window, min_periods=min_periods).min()
        )
        out[f"return_max_{window}bar"] = (
            out["log_return_1bar"].rolling(window, min_periods=min_periods).max()
        )
        out[f"range_mean_{window}bar"] = (
            out["high_low_log_range"].rolling(window, min_periods=min_periods).mean()
        )
        out[f"volume_mean_{window}bar"] = (
            out["log_volume"].rolling(window, min_periods=min_periods).mean()
        )
        out[f"volume_std_{window}bar"] = (
            out["log_volume"].rolling(window, min_periods=min_periods).std(ddof=0)
        )
        out[f"close_to_sma_{window}bar"] = np.log(
            out["close"] / out["close"].rolling(window, min_periods=min_periods).mean()
        )
        rolling_high = out["close"].rolling(window, min_periods=min_periods).max()
        rolling_low = out["close"].rolling(window, min_periods=min_periods).min()
        out[f"drawdown_from_high_{window}bar"] = np.log(out["close"] / rolling_high)
        out[f"close_to_low_{window}bar"] = np.log(out["close"] / rolling_low)
        out[f"volume_z_{window}bar"] = (
            (out["log_volume"] - out[f"volume_mean_{window}bar"])
            / out[f"volume_std_{window}bar"].replace(0, np.nan)
        )

    hour = out.index.hour.to_numpy(dtype=float)
    dayofweek = out.index.dayofweek.to_numpy(dtype=float)

    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * dayofweek / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dayofweek / 7.0)

    feature_cols = [
        "log_return_1bar",
        "negative_log_return_1bar",
        "open_gap_log_return",
        "close_open_log_return",
        "high_low_log_range",
        "close_high_position",
        "log_volume",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
    ]

    for window in windows:
        feature_cols.extend(
            [
                f"return_mean_{window}bar",
                f"return_std_{window}bar",
                f"downside_std_{window}bar",
                f"return_min_{window}bar",
                f"return_max_{window}bar",
                f"range_mean_{window}bar",
                f"volume_mean_{window}bar",
                f"volume_std_{window}bar",
                f"close_to_sma_{window}bar",
                f"drawdown_from_high_{window}bar",
                f"close_to_low_{window}bar",
                f"volume_z_{window}bar",
            ]
        )

    features = out[feature_cols].replace([np.inf, -np.inf], np.nan).dropna()

    if features.empty:
        raise ValueError("Nach Feature Engineering bleiben keine gültigen Zeilen übrig.")

    return features, feature_cols


def make_hourly_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    return make_bar_features(df)


def build_daily_event_labels(
    df: pd.DataFrame,
    event_threshold: float,
    event_direction: EventDirection,
    min_hours_per_day: int,
) -> pd.DataFrame:
    """
    Bildet Tagesrenditen aus den letzten verfügbaren Schlusskursen je Tag.

    down:
        event = 1, falls daily_return <= -event_threshold

    up:
        event = 1, falls daily_return >= event_threshold
    """
    if event_threshold <= 0:
        raise ValueError("event_threshold muss strikt positiv sein, z.B. 0.10 für 10%.")

    if event_direction not in {"down", "up"}:
        raise ValueError("event_direction muss 'down' oder 'up' sein.")

    if min_hours_per_day <= 0:
        raise ValueError("min_hours_per_day muss strikt positiv sein.")

    daily_count = df["close"].resample("1D").count()
    daily_close = df["close"].resample("1D").last()

    valid_days = daily_count >= min_hours_per_day
    daily_close = daily_close.loc[valid_days].dropna()

    if len(daily_close) < 3:
        raise ValueError("Zu wenige gültige Tage für Tagesrenditen. Prüfe --min-hours-per-day.")

    daily_return = daily_close.pct_change()
    labels = pd.DataFrame({"daily_return": daily_return}).dropna()

    if event_direction == "down":
        labels["event"] = (labels["daily_return"] <= -event_threshold).astype(np.int64)
    else:
        labels["event"] = (labels["daily_return"] >= event_threshold).astype(np.int64)

    if labels.empty:
        raise ValueError("Keine Tageslabels erzeugt.")

    return labels


def build_daily_closes(df: pd.DataFrame, min_hours_per_day: int) -> pd.DataFrame:
    if min_hours_per_day <= 0:
        raise ValueError("min_hours_per_day muss strikt positiv sein.")

    daily_count = df["close"].resample("1D").count()
    daily_close = df["close"].resample("1D").last()

    daily = pd.DataFrame(
        {
            "close": daily_close,
            "observations": daily_count,
        }
    )
    daily = daily[daily["observations"] >= int(min_hours_per_day)].dropna(subset=["close"])

    if len(daily) < 3:
        raise ValueError("Zu wenige gültige Tage für Tagesrenditen. Prüfe --min-hours-per-day.")

    if (daily["close"] <= 0).any():
        raise ValueError("Alle Tages-Schlusskurse müssen strikt positiv sein.")

    return daily


def _validate_forward_bar_event_config(
    event_threshold: float,
    event_direction: EventDirection,
    prediction_horizon_bars: int,
    sample_stride_bars: int,
    return_mode: ReturnMode,
) -> None:
    if event_threshold <= 0:
        raise ValueError("event_threshold muss strikt positiv sein, z.B. 0.10 für 10%.")

    if event_direction not in {"down", "up"}:
        raise ValueError("event_direction muss 'down' oder 'up' sein.")

    if prediction_horizon_bars <= 0:
        raise ValueError("prediction_horizon_bars muss strikt positiv sein.")

    if sample_stride_bars <= 0:
        raise ValueError("sample_stride_bars muss strikt positiv sein.")

    if return_mode not in {"cumulative", "step"}:
        raise ValueError("return_mode muss 'cumulative' oder 'step' sein.")


def build_forward_bar_gap_event_labels(
    df: pd.DataFrame,
    event_threshold: float,
    event_direction: EventDirection,
    prediction_horizon_bars: int,
    sample_stride_bars: int,
    return_mode: ReturnMode,
) -> pd.DataFrame:
    """
    Bildet Labels für die kurzfristige LSTM-Prognose.

    Für jeden Forecast-Cutoff t endet die Feature-Sequenz bei t. Das Label ist
    1, wenn der gewählte Zukunftsreturn in den nächsten prediction_horizon_bars
    die Schwelle reißt. return_mode='cumulative' misst gegen close[t],
    return_mode='step' misst einzelne Bar-to-Bar-Returns.
    """
    _validate_forward_bar_event_config(
        event_threshold=event_threshold,
        event_direction=event_direction,
        prediction_horizon_bars=prediction_horizon_bars,
        sample_stride_bars=sample_stride_bars,
        return_mode=return_mode,
    )

    if "close" not in df.columns:
        raise ValueError("OHLCV-Daten müssen eine Spalte 'close' enthalten.")

    dates = pd.DatetimeIndex(df.index)
    closes = df["close"].to_numpy(dtype=float)
    rows: List[Dict[str, Any]] = []
    horizon = int(prediction_horizon_bars)
    last_cutoff_idx = len(df) - horizon - 1

    if last_cutoff_idx < 0:
        raise ValueError("Nicht genug Bar-Daten für den gewählten Prognosehorizont.")

    for cutoff_idx in range(0, last_cutoff_idx + 1, int(sample_stride_bars)):
        cutoff_close = float(closes[cutoff_idx])
        cutoff_timestamp = pd.Timestamp(dates[cutoff_idx])
        horizon_end_idx = cutoff_idx + horizon

        worst_future_return: Optional[float] = None
        best_future_return: Optional[float] = None
        event = False
        event_idx: Optional[int] = None
        event_return: Optional[float] = None

        for idx in range(cutoff_idx + 1, horizon_end_idx + 1):
            previous_close = (
                cutoff_close if return_mode == "cumulative" else float(closes[idx - 1])
            )
            current_close = float(closes[idx])

            if previous_close <= 0 or current_close <= 0:
                raise ValueError("Alle Schlusskurse im Label-Fenster müssen strikt positiv sein.")

            future_return = current_close / previous_close - 1.0
            worst_future_return = (
                future_return
                if worst_future_return is None
                else min(worst_future_return, future_return)
            )
            best_future_return = (
                future_return
                if best_future_return is None
                else max(best_future_return, future_return)
            )

            triggered = (
                future_return <= -float(event_threshold)
                if event_direction == "down"
                else future_return >= float(event_threshold)
            )

            if triggered:
                event = True
                event_idx = idx
                event_return = float(future_return)
                break

        fallback_window_return = (
            worst_future_return if event_direction == "down" else best_future_return
        )
        target_window_return = (
            event_return if event_return is not None else fallback_window_return
        )

        rows.append(
            {
                "cutoff_timestamp": cutoff_timestamp,
                "feature_cutoff": cutoff_timestamp,
                "forecast_start_timestamp": pd.Timestamp(dates[cutoff_idx + 1]),
                "forecast_end_timestamp": pd.Timestamp(dates[horizon_end_idx]),
                "cutoff_close": cutoff_close,
                "event": int(event),
                "event_timestamp": pd.Timestamp(dates[event_idx]) if event_idx is not None else pd.NaT,
                "event_return": np.nan if event_return is None else float(event_return),
                "target_window_return": (
                    0.0 if target_window_return is None else float(target_window_return)
                ),
                "worst_future_return": (
                    0.0 if worst_future_return is None else float(worst_future_return)
                ),
                "best_future_return": (
                    0.0 if best_future_return is None else float(best_future_return)
                ),
                "prediction_horizon_bars": horizon,
                "return_mode": return_mode,
            }
        )

    labels = pd.DataFrame(rows)

    if labels.empty:
        raise ValueError("Keine Forward-Bar-Event-Labels erzeugt.")

    labels = labels.set_index("cutoff_timestamp", drop=False)

    if len(labels["event"].unique()) < 2:
        raise ValueError(
            "Die Zielvariable enthält nur eine Klasse. Für Training werden Event- und Nicht-Event-Horizonte benötigt. "
            "Passe --event-threshold an, erhöhe die Datenhistorie oder reduziere --sample-stride-bars."
        )

    return labels


def build_supervised_sequences(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    sequence_hours: int,
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, np.ndarray, pd.DataFrame]:
    """
    Für jeden Forecast-Cutoff wird eine Sequenz aus den letzten sequence_hours
    Bars bis inklusive Feature-Cutoff gebaut. Ziel ist ein Gap in den nächsten
    Horizon-Bars.
    """
    if sequence_hours <= 0:
        raise ValueError("sequence_hours muss strikt positiv sein.")

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    date_list: List[pd.Timestamp] = []
    target_return_list: List[float] = []
    sample_info_rows: List[Dict[str, Any]] = []

    feature_values = features.to_numpy(dtype=np.float32)
    feature_index = features.index

    for target_day, row in labels.iterrows():
        cutoff = pd.Timestamp(row.get("feature_cutoff", target_day))

        end_pos = int(feature_index.searchsorted(cutoff, side="right"))
        start_pos = end_pos - sequence_hours

        if start_pos < 0:
            continue

        sequence = feature_values[start_pos:end_pos]

        if sequence.shape[0] != sequence_hours:
            continue

        X_list.append(sequence)
        y_list.append(int(row["event"]))
        date_list.append(pd.Timestamp(target_day))

        target_window_return = (
            float(row["target_window_return"])
            if pd.notna(row.get("target_window_return", np.nan))
            else np.nan
        )
        if math.isfinite(target_window_return):
            target_return = target_window_return
        else:
            event_return = float(row["event_return"]) if pd.notna(row.get("event_return", np.nan)) else np.nan
            if math.isfinite(event_return):
                target_return = event_return
            elif "worst_future_return" in row:
                target_return = float(row["worst_future_return"])
            else:
                target_return = float(row.get("daily_return", 0.0))

        target_return_list.append(target_return)
        sample_info_rows.append(dict(row))

    if not X_list:
        raise ValueError(
            "Keine supervised Sequenzen erzeugt. Reduziere --sequence-hours oder prüfe die Datenlänge."
        )

    X = np.stack(X_list).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    dates = pd.DatetimeIndex(date_list)
    target_returns = np.asarray(target_return_list, dtype=np.float64)
    sample_info = pd.DataFrame(sample_info_rows, index=dates)

    if len(np.unique(y)) < 2:
        raise ValueError(
            "Die Zielvariable enthält nur eine Klasse. Für Training werden Event- und Nicht-Event-Horizonte benötigt. "
            "Passe --event-threshold an oder verwende mehr Daten."
        )

    return X, y, dates, target_returns, sample_info


def temporal_train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.DatetimeIndex,
    target_returns: np.ndarray,
    sample_info: pd.DataFrame,
    train_frac: float,
    val_frac: float,
    purge_samples: int = 0,
) -> Dict[str, Any]:
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac muss im Intervall (0, 1) liegen.")

    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac muss im Intervall (0, 1) liegen.")

    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac muss kleiner als 1 sein.")

    n = len(y)

    if n < 30:
        raise ValueError("Mindestens 30 Tages-Samples werden für einen sinnvollen Split erwartet.")

    n_train = int(math.floor(n * train_frac))
    n_val = int(math.floor(n * val_frac))
    n_test = n - n_train - n_val

    if min(n_train, n_val, n_test) <= 0:
        raise ValueError("Ungültiger Split. Prüfe train_frac und val_frac.")

    purge = max(0, int(purge_samples))
    train_end = n_train - purge
    val_start = n_train
    val_end = n_train + n_val - purge
    test_start = n_train + n_val

    if train_end <= 0 or val_end <= val_start or test_start >= n:
        raise ValueError(
            "Split ist nach Purging zu klein. Reduziere --horizon-bars, "
            "--prediction-days oder passe train/val-Fraktionen an."
        )

    splits = {
        "train": slice(0, train_end),
        "val": slice(val_start, val_end),
        "test": slice(test_start, n),
    }

    result: Dict[str, Any] = {}

    for name, sl in splits.items():
        result[f"X_{name}"] = X[sl]
        result[f"y_{name}"] = y[sl]
        result[f"dates_{name}"] = dates[sl]
        result[f"returns_{name}"] = target_returns[sl]
        result[f"sample_info_{name}"] = sample_info.iloc[sl].copy()

    if len(np.unique(result["y_train"])) < 2:
        raise ValueError(
            "Der Trainingssplit enthält nur eine Klasse. Verwende mehr Daten, ändere die Split-Fraktionen "
            "oder reduziere den Event-Schwellenwert."
        )

    return result


def fit_standardizer(X_train: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()

    n_samples, sequence_hours, n_features = X_train.shape
    scaler.fit(X_train.reshape(n_samples * sequence_hours, n_features))

    return scaler


def transform_with_standardizer(X: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    n_samples, sequence_hours, n_features = X.shape

    transformed = scaler.transform(X.reshape(n_samples * sequence_hours, n_features))

    return transformed.reshape(n_samples, sequence_hours, n_features).astype(np.float32)


def make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = GapSequenceDataset(X, y)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
    )


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def compute_top_rate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    rates: Sequence[float] = (0.05, 0.10, 0.20),
) -> Dict[str, Dict[str, float]]:
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities).astype(float)
    total_events = int(np.sum(y_true == 1))
    result: Dict[str, Dict[str, float]] = {}

    if len(y_true) == 0:
        return result

    order = np.argsort(-probabilities)

    for rate in rates:
        if not 0.0 < float(rate) <= 1.0:
            continue

        n_top = max(1, int(math.ceil(len(y_true) * float(rate))))
        selected = order[:n_top]
        tp_top = int(np.sum(y_true[selected] == 1))
        precision = float(tp_top / n_top)
        recall = float(tp_top / total_events) if total_events > 0 else 0.0
        threshold = float(np.min(probabilities[selected])) if len(selected) else 1.0
        key = f"top_{int(round(float(rate) * 100))}pct"
        result[key] = {
            "selected": float(n_top),
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "events_captured": float(tp_top),
        }

    return result


def compute_metrics_from_predictions(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities).astype(float)
    y_pred = np.asarray(y_pred).astype(int)

    if len(y_true) != len(probabilities) or len(y_true) != len(y_pred):
        raise ValueError("y_true, probabilities und y_pred müssen gleich lang sein.")

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    metrics: Dict[str, Any] = {
        "n": float(len(y_true)),
        "positive_rate": float(np.mean(y_true)),
        "mean_probability": float(np.mean(probabilities)),
        "mean_probability_event": (
            float(np.mean(probabilities[y_true == 1])) if np.any(y_true == 1) else None
        ),
        "mean_probability_non_event": (
            float(np.mean(probabilities[y_true == 0])) if np.any(y_true == 0) else None
        ),
        "predicted_positive_rate": float(np.mean(y_pred)),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "brier": float(brier_score_loss(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "top_rate_metrics": compute_top_rate_metrics(y_true, probabilities),
    }

    clipped = np.clip(probabilities, 1e-6, 1.0 - 1e-6)

    try:
        metrics["log_loss"] = float(log_loss(y_true, clipped))
    except ValueError:
        metrics["log_loss"] = None

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities))
        metrics["pr_auc"] = float(average_precision_score(y_true, probabilities))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None

    return metrics


def compute_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    decision_threshold: float,
) -> Dict[str, Any]:
    probabilities = np.asarray(probabilities, dtype=float)
    y_pred = (probabilities >= float(decision_threshold)).astype(int)
    return compute_metrics_from_predictions(y_true, probabilities, y_pred)


def fbeta_from_counts(tp: int, fp: int, fn: int, beta: float) -> float:
    beta2 = float(beta) ** 2
    denom = (1.0 + beta2) * tp + beta2 * fn + fp
    return float((1.0 + beta2) * tp / denom) if denom > 0 else 0.0


def threshold_grid_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    thresholds: Sequence[float],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for threshold in thresholds:
        metrics = compute_metrics(y_true, probabilities, float(threshold))
        cm = metrics["confusion_matrix"]
        rows.append(
            {
                "threshold": float(threshold),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "f2": fbeta_from_counts(cm["tp"], cm["fp"], cm["fn"], beta=2.0),
                "predicted_positive_rate": metrics["predicted_positive_rate"],
                "tn": cm["tn"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tp": cm["tp"],
            }
        )

    return pd.DataFrame(rows)


def parse_threshold_grid(raw: Optional[str]) -> np.ndarray:
    if raw:
        values = [float(part.strip()) for part in raw.split(",") if part.strip()]
        if not values:
            raise ValueError("--threshold-grid darf nicht leer sein.")
        grid = np.asarray(values, dtype=float)
    else:
        grid = np.linspace(0.01, 0.99, 99, dtype=float)

    if ((grid < 0.0) | (grid > 1.0)).any():
        raise ValueError("Alle Threshold-Werte müssen im Intervall [0, 1] liegen.")

    return np.unique(grid)


def select_decision_threshold(
    y_val: np.ndarray,
    val_probabilities: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[float, Dict[str, Any], pd.DataFrame]:
    mode = str(args.threshold_mode)
    thresholds = parse_threshold_grid(args.threshold_grid)
    if args.threshold_grid is None and len(val_probabilities) > 0:
        probability_quantiles = np.quantile(
            np.asarray(val_probabilities, dtype=float),
            np.linspace(0.01, 0.99, 99, dtype=float),
        )
        thresholds = np.unique(
            np.clip(
                np.concatenate([thresholds, probability_quantiles]),
                0.0,
                1.0,
            )
        )

    grid = threshold_grid_metrics(
        y_true=y_val,
        probabilities=val_probabilities,
        thresholds=thresholds,
    )
    max_alert_rate = float(args.max_alert_rate)
    if not 0.0 < max_alert_rate <= 1.0:
        raise ValueError("--max-alert-rate muss im Intervall (0, 1] liegen.")
    capped_grid = grid[grid["predicted_positive_rate"] <= max_alert_rate]
    candidate_grid = capped_grid if not capped_grid.empty else grid

    if mode == "fixed":
        selected_threshold = float(args.decision_threshold)
        selection_reason = "fixed"
    elif mode == "best-f1":
        row = candidate_grid.sort_values(["f1", "precision", "threshold"], ascending=[False, False, False]).iloc[0]
        selected_threshold = float(row["threshold"])
        selection_reason = "max_validation_f1_alert_capped"
    elif mode == "best-f2":
        row = candidate_grid.sort_values(["f2", "recall", "precision", "threshold"], ascending=[False, False, False, False]).iloc[0]
        selected_threshold = float(row["threshold"])
        selection_reason = "max_validation_f2_alert_capped"
    elif mode == "target-recall":
        target_recall = float(args.target_recall)
        if not 0.0 <= target_recall <= 1.0:
            raise ValueError("--target-recall muss im Intervall [0, 1] liegen.")
        candidates = candidate_grid[candidate_grid["recall"] >= target_recall]
        if candidates.empty:
            row = candidate_grid.sort_values(["recall", "precision", "threshold"], ascending=[False, False, False]).iloc[0]
            selection_reason = "target_recall_unavailable_max_capped_recall"
        else:
            row = candidates.sort_values(["precision", "f2", "threshold"], ascending=[False, False, False]).iloc[0]
            selection_reason = "target_recall_best_precision_alert_capped"
        selected_threshold = float(row["threshold"])
    elif mode == "top-rate":
        top_rate = float(args.top_rate)
        if not 0.0 < top_rate <= 1.0:
            raise ValueError("--top-rate muss im Intervall (0, 1] liegen.")
        selected_threshold = float(np.quantile(val_probabilities, 1.0 - top_rate))
        selection_reason = "validation_probability_quantile"
    else:
        raise ValueError("--threshold-mode ist ungültig.")

    selected_metrics = compute_metrics(y_val, val_probabilities, selected_threshold)
    return selected_threshold, {
        "threshold_mode": mode,
        "selected_threshold": selected_threshold,
        "selection_reason": selection_reason,
        "max_alert_rate": max_alert_rate,
        "validation_metrics_at_selected_threshold": selected_metrics,
    }, grid


def evaluate_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()

    all_logits: List[np.ndarray] = []
    all_y: List[np.ndarray] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb).detach().cpu().numpy()

            all_logits.append(logits)
            all_y.append(yb.numpy())

    return np.concatenate(all_logits), np.concatenate(all_y).astype(int)


def train_one_model(
    model: GapEventLSTM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    y_train: np.ndarray,
    config: TrainConfig,
    device: torch.device,
) -> Tuple[GapEventLSTM, Dict[str, List[float]]]:
    positives = int(np.sum(y_train == 1))
    negatives = int(np.sum(y_train == 0))

    if positives <= 0 or negatives <= 0:
        raise ValueError("Der Trainingssplit muss positive und negative Beispiele enthalten.")

    pos_weight_value = negatives / positives
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)

    if config.loss_type not in {"weighted-bce", "focal"}:
        raise ValueError("loss_type muss 'weighted-bce' oder 'focal' sein.")
    if config.focal_gamma < 0:
        raise ValueError("focal_gamma darf nicht negativ sein.")

    bce_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def criterion(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if config.loss_type == "weighted-bce":
            return bce_criterion(logits, targets)

        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=pos_weight,
            reduction="none",
        )
        p = torch.sigmoid(logits)
        p_t = p * targets + (1.0 - p) * (1.0 - targets)
        focal_weight = torch.pow(1.0 - p_t, float(config.focal_gamma))
        return torch.mean(focal_weight * bce)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(1, config.patience // 3),
    )

    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_loss = float("inf")
    bad_epochs = 0

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
    }

    model.to(device)

    for epoch in range(1, config.epochs + 1):
        model.train()

        train_losses: List[float] = []

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(xb)
            loss = criterion(logits, yb)

            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)

            optimizer.step()

            train_losses.append(float(loss.detach().cpu().item()))

        model.eval()

        val_losses: List[float] = []

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                logits = model(xb)
                loss = criterion(logits, yb)

                val_losses.append(float(loss.detach().cpu().item()))

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        scheduler.step(val_loss)

        if config.verbose_epochs:
            print(
                f"Epoch {epoch:03d}/{config.epochs} | "
                f"train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | "
                f"lr={optimizer.param_groups[0]['lr']:.3g}",
                flush=True,
            )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            bad_epochs = 0
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
        else:
            bad_epochs += 1

            if bad_epochs >= config.patience:
                if config.verbose_epochs:
                    print(
                        f"Early Stopping nach Epoch {epoch}. Beste val_loss={best_val_loss:.6f}",
                        flush=True,
                    )
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


def fit_platt_calibrator(
    logits: np.ndarray,
    y_true: np.ndarray,
) -> Optional[LogisticRegression]:
    """
    Kalibriert die LSTM-Logits auf dem Validierungssplit per logistischer Regression.
    Das verbessert häufig die Interpretierbarkeit als Wahrscheinlichkeit.
    """
    if len(np.unique(y_true)) < 2:
        warnings.warn(
            "Validierungssplit enthält nur eine Klasse. Es wird keine Platt-Kalibrierung trainiert.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    calibrator = LogisticRegression(solver="lbfgs")
    calibrator.fit(logits.reshape(-1, 1), y_true.astype(int))

    return calibrator


def calibrated_probabilities(
    logits: np.ndarray,
    calibrator: Optional[LogisticRegression],
) -> np.ndarray:
    if calibrator is None:
        return sigmoid_np(logits)

    return calibrator.predict_proba(logits.reshape(-1, 1))[:, 1]


def save_checkpoint(
    path: str,
    model: GapEventLSTM,
    data_config: DataConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    feature_cols: Sequence[str],
    scaler: StandardScaler,
    calibrator: Optional[LogisticRegression],
    history: Dict[str, List[float]],
    metrics: Dict[str, Any],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "data_config": asdict(data_config),
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
        "feature_cols": list(feature_cols),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "scaler_var": scaler.var_.tolist(),
        "calibrator": pickle.dumps(calibrator) if calibrator is not None else None,
        "history": history,
        "metrics": metrics,
    }

    torch.save(checkpoint, output)


def load_checkpoint(path: str, map_location: str = "cpu") -> Dict[str, Any]:
    if not Path(path).exists():
        raise FileNotFoundError(f"Checkpoint existiert nicht: {path}")

    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=map_location)

    return checkpoint


def scaler_from_checkpoint(checkpoint: Dict[str, Any]) -> StandardScaler:
    scaler = StandardScaler()

    scaler.mean_ = np.asarray(checkpoint["scaler_mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(checkpoint["scaler_scale"], dtype=np.float64)
    scaler.var_ = np.asarray(checkpoint["scaler_var"], dtype=np.float64)
    scaler.n_features_in_ = int(len(scaler.mean_))

    return scaler


def calibrator_from_checkpoint(checkpoint: Dict[str, Any]) -> Optional[LogisticRegression]:
    payload = checkpoint.get("calibrator")

    if payload is None:
        return None

    return pickle.loads(payload)


def data_config_from_checkpoint(checkpoint: Dict[str, Any]) -> DataConfig:
    payload = dict(checkpoint["data_config"])

    payload.pop("maturity_days", None)
    payload.pop("gap_window_days", None)
    payload.pop("sample_stride_days", None)

    interval = str(payload.get("interval", DEFAULT_INTERVAL))
    prediction_days = float(payload.get("prediction_days", DEFAULT_PREDICTION_DAYS))

    if "prediction_horizon_bars" not in payload:
        payload["prediction_horizon_bars"] = resolve_prediction_horizon_bars(
            interval=interval,
            prediction_days=prediction_days,
            horizon_bars=None,
        )

    payload.setdefault("prediction_days", prediction_days)
    payload.setdefault("sample_stride_bars", DEFAULT_SAMPLE_STRIDE_BARS)
    payload.setdefault("return_mode", DEFAULT_RETURN_MODE)

    allowed = {field.name for field in fields(DataConfig)}
    filtered = {key: value for key, value in payload.items() if key in allowed}

    return DataConfig(**filtered)


def prepare_dataset(path: str, data_config: DataConfig) -> Dict[str, Any]:
    ohlcv = load_ohlcv_history(path, data_config)

    features, feature_cols = make_bar_features(ohlcv)

    labels = build_forward_bar_gap_event_labels(
        ohlcv,
        event_threshold=data_config.event_threshold,
        event_direction=data_config.event_direction,
        prediction_horizon_bars=data_config.prediction_horizon_bars,
        sample_stride_bars=data_config.sample_stride_bars,
        return_mode=data_config.return_mode,
    )

    X, y, dates, target_returns, sample_info = build_supervised_sequences(
        features=features,
        labels=labels,
        sequence_hours=data_config.sequence_hours,
    )

    return {
        "ohlcv": ohlcv,
        "features": features,
        "feature_cols": feature_cols,
        "labels": labels,
        "X": X,
        "y": y,
        "dates": dates,
        "target_returns": target_returns,
        "sample_info": sample_info,
    }


def write_predictions_csv(
    path: str,
    sample_info: pd.DataFrame,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    decision_threshold: float,
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    df = predictions_frame(
        sample_info=sample_info,
        y_true=y_true,
        probabilities=probabilities,
        decision_threshold=decision_threshold,
    )
    df.insert(0, "selected_threshold", float(decision_threshold))

    df.to_csv(output, index=False)


def predictions_frame(
    sample_info: pd.DataFrame,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    decision_threshold: float,
    fold_number: Optional[int] = None,
) -> pd.DataFrame:
    df = sample_info.reset_index(drop=True).copy()
    df["event"] = np.asarray(y_true, dtype=int)
    df["event_probability"] = np.asarray(probabilities, dtype=float)
    df["predicted_event"] = (df["event_probability"] >= float(decision_threshold)).astype(int)

    if fold_number is not None:
        df.insert(0, "fold", int(fold_number))

    return df


def evaluate_event_episodes(
    predictions: pd.DataFrame,
    interval: str,
    horizon_bars: int,
) -> Dict[str, Any]:
    if predictions.empty:
        return {
            "actual_event_episodes": 0,
            "hit_event_episodes": 0,
            "missed_event_episodes": 0,
            "episode_recall": None,
            "false_alarm_episodes": 0,
        }

    interval_delta = _interval_to_timedelta(interval)
    if interval_delta is None:
        return {
            "actual_event_episodes": None,
            "hit_event_episodes": None,
            "missed_event_episodes": None,
            "episode_recall": None,
            "false_alarm_episodes": None,
        }

    episode_gap = interval_delta * max(1, int(horizon_bars))
    df = predictions.copy()
    df["cutoff_timestamp"] = pd.to_datetime(df["cutoff_timestamp"], utc=True, errors="coerce")
    df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], utc=True, errors="coerce")

    event_times = (
        df.loc[(df["event"].astype(int) == 1) & df["event_timestamp"].notna(), "event_timestamp"]
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )

    actual_episodes: List[List[pd.Timestamp]] = []
    current: List[pd.Timestamp] = []
    previous: Optional[pd.Timestamp] = None

    for event_time in event_times:
        ts = pd.Timestamp(event_time)
        if previous is None or ts - previous <= episode_gap:
            current.append(ts)
        else:
            actual_episodes.append(current)
            current = [ts]
        previous = ts

    if current:
        actual_episodes.append(current)

    hit_episodes = 0
    for episode in actual_episodes:
        episode_set = set(episode)
        episode_rows = df[df["event_timestamp"].isin(episode_set)]
        if (episode_rows["predicted_event"].astype(int) == 1).any():
            hit_episodes += 1

    actual_episode_count = len(actual_episodes)
    missed_episodes = actual_episode_count - hit_episodes
    episode_recall = (
        float(hit_episodes / actual_episode_count) if actual_episode_count > 0 else None
    )

    false_alarm_rows = (
        df[(df["predicted_event"].astype(int) == 1) & (df["event"].astype(int) == 0)]
        .sort_values("cutoff_timestamp")
        .reset_index(drop=True)
    )
    false_alarm_episodes = 0
    previous_alert: Optional[pd.Timestamp] = None

    for cutoff in false_alarm_rows["cutoff_timestamp"]:
        ts = pd.Timestamp(cutoff)
        if previous_alert is None or ts - previous_alert > episode_gap:
            false_alarm_episodes += 1
        previous_alert = ts

    return {
        "actual_event_episodes": int(actual_episode_count),
        "hit_event_episodes": int(hit_episodes),
        "missed_event_episodes": int(missed_episodes),
        "episode_recall": episode_recall,
        "false_alarm_episodes": int(false_alarm_episodes),
    }


def flatten_metric_row(prefix: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {}

    for key, value in metrics.items():
        if key == "confusion_matrix":
            for cm_key, cm_value in value.items():
                row[f"{prefix}_cm_{cm_key}"] = cm_value
        elif isinstance(value, dict):
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, dict):
                    for nested_key, nested_value in sub_value.items():
                        row[f"{prefix}_{key}_{sub_key}_{nested_key}"] = nested_value
                else:
                    row[f"{prefix}_{key}_{sub_key}"] = sub_value
        else:
            row[f"{prefix}_{key}"] = value

    return row


def build_data_config_from_args(args: argparse.Namespace, prediction_horizon_bars: int) -> DataConfig:
    return DataConfig(
        timestamp_col=args.timestamp_col,
        open_col=args.open_col,
        high_col=args.high_col,
        low_col=args.low_col,
        close_col=args.close_col,
        volume_col=args.volume_col,
        input_timezone=args.input_timezone,
        market_timezone=args.market_timezone,
        sequence_hours=args.sequence_hours,
        event_threshold=args.event_threshold,
        event_direction=args.event_direction,
        min_hours_per_day=args.min_hours_per_day,
        data_source=args.data_source,
        symbol=args.symbol,
        interval=args.interval,
        prediction_days=args.prediction_days,
        prediction_horizon_bars=prediction_horizon_bars,
        sample_stride_bars=args.sample_stride_bars,
        return_mode=args.return_mode,
    )


def build_train_config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        decision_threshold=args.decision_threshold,
        seed=args.seed,
        device=args.device,
        verbose_epochs=args.verbose_epochs,
        loss_type=args.loss_type,
        focal_gamma=args.focal_gamma,
    )


def fit_lstm_for_splits(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_val_raw: np.ndarray,
    y_val: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    feature_cols: Sequence[str],
    args: argparse.Namespace,
    train_config: TrainConfig,
    device: torch.device,
) -> Dict[str, Any]:
    scaler = fit_standardizer(X_train_raw)

    X_train = transform_with_standardizer(X_train_raw, scaler)
    X_val = transform_with_standardizer(X_val_raw, scaler)
    X_test = transform_with_standardizer(X_test_raw, scaler)

    train_loader = make_loader(X_train, y_train, batch_size=args.batch_size, shuffle=True)
    val_loader = make_loader(X_val, y_val, batch_size=args.batch_size, shuffle=False)
    test_loader = make_loader(X_test, y_test, batch_size=args.batch_size, shuffle=False)

    model_config = ModelConfig(
        input_dim=len(feature_cols),
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    model = GapEventLSTM(model_config)

    model, history = train_one_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        y_train=y_train,
        config=train_config,
        device=device,
    )

    train_logits, train_y = evaluate_logits(model, train_loader, device)
    val_logits, val_y = evaluate_logits(model, val_loader, device)
    calibrator = fit_platt_calibrator(val_logits, val_y)
    test_logits, test_y = evaluate_logits(model, test_loader, device)

    train_prob = calibrated_probabilities(train_logits, calibrator)
    val_prob = calibrated_probabilities(val_logits, calibrator)
    test_prob = calibrated_probabilities(test_logits, calibrator)
    selected_threshold, threshold_selection, threshold_grid = select_decision_threshold(
        y_val=val_y,
        val_probabilities=val_prob,
        args=args,
    )

    return {
        "model": model,
        "model_config": model_config,
        "scaler": scaler,
        "calibrator": calibrator,
        "history": history,
        "train_y": train_y,
        "val_y": val_y,
        "test_y": test_y,
        "train_prob": train_prob,
        "val_prob": val_prob,
        "test_prob": test_prob,
        "selected_threshold": selected_threshold,
        "threshold_selection": threshold_selection,
        "threshold_grid": threshold_grid,
        "metrics": {
            "train": compute_metrics(train_y, train_prob, selected_threshold),
            "val": compute_metrics(val_y, val_prob, selected_threshold),
            "test": compute_metrics(test_y, test_prob, selected_threshold),
        },
    }


def train_command(args: argparse.Namespace) -> None:
    prediction_horizon_bars = resolve_prediction_horizon_bars(
        interval=args.interval,
        prediction_days=args.prediction_days,
        horizon_bars=args.horizon_bars,
    )

    data_config = DataConfig(
        timestamp_col=args.timestamp_col,
        open_col=args.open_col,
        high_col=args.high_col,
        low_col=args.low_col,
        close_col=args.close_col,
        volume_col=args.volume_col,
        input_timezone=args.input_timezone,
        market_timezone=args.market_timezone,
        sequence_hours=args.sequence_hours,
        event_threshold=args.event_threshold,
        event_direction=args.event_direction,
        min_hours_per_day=args.min_hours_per_day,
        data_source=args.data_source,
        symbol=args.symbol,
        interval=args.interval,
        prediction_days=args.prediction_days,
        prediction_horizon_bars=prediction_horizon_bars,
        sample_stride_bars=args.sample_stride_bars,
        return_mode=args.return_mode,
    )

    train_config = build_train_config_from_args(args)

    if args.sequence_hours <= 0:
        raise ValueError("--sequence-hours muss strikt positiv sein.")

    if args.event_threshold <= 0:
        raise ValueError("--event-threshold muss strikt positiv sein.")

    set_seed(args.seed)

    device = resolve_device(args.device)

    prepared = prepare_dataset(args.data, data_config)

    X = prepared["X"]
    y = prepared["y"]
    dates = prepared["dates"]
    target_returns = prepared["target_returns"]
    sample_info = prepared["sample_info"]
    feature_cols = prepared["feature_cols"]

    split = temporal_train_val_test_split(
        X=X,
        y=y,
        dates=dates,
        target_returns=target_returns,
        sample_info=sample_info,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        purge_samples=int(math.ceil(prediction_horizon_bars / max(1, int(args.sample_stride_bars)))),
    )

    scaler = fit_standardizer(split["X_train"])

    X_train = transform_with_standardizer(split["X_train"], scaler)
    X_val = transform_with_standardizer(split["X_val"], scaler)
    X_test = transform_with_standardizer(split["X_test"], scaler)

    y_train = split["y_train"]
    y_val = split["y_val"]
    y_test = split["y_test"]

    train_loader = make_loader(
        X_train,
        y_train,
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = make_loader(
        X_val,
        y_val,
        batch_size=args.batch_size,
        shuffle=False,
    )
    test_loader = make_loader(
        X_test,
        y_test,
        batch_size=args.batch_size,
        shuffle=False,
    )

    model_config = ModelConfig(
        input_dim=len(feature_cols),
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )

    model = GapEventLSTM(model_config)

    print("Datensatz:", flush=True)
    print(f"  Samples gesamt: {len(y)}", flush=True)
    print(f"  Features: {len(feature_cols)}", flush=True)
    print(f"  Datenquelle: {args.data}", flush=True)
    print(f"  Symbol/Intervall: {args.symbol}/{args.interval}", flush=True)
    print(f"  Sequenzlänge: {args.sequence_hours} Bars", flush=True)
    print(f"  Event-Richtung: {args.event_direction}", flush=True)
    print(f"  Event-Schwelle: {args.event_threshold:.6g}", flush=True)
    print(f"  Prognosehorizont: {prediction_horizon_bars} Bars ({args.prediction_days:g} Tage)", flush=True)
    print(f"  Return-Modus: {args.return_mode}", flush=True)
    print(f"  Sample-Schritt: {args.sample_stride_bars} Bars", flush=True)
    print(f"  Event-Rate gesamt: {np.mean(y):.6f}", flush=True)
    print(f"  Train/Val/Test: {len(y_train)}/{len(y_val)}/{len(y_test)}", flush=True)
    print(f"  Device: {device}", flush=True)

    model, history = train_one_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        y_train=y_train,
        config=train_config,
        device=device,
    )

    val_logits, val_y = evaluate_logits(model, val_loader, device)
    calibrator = fit_platt_calibrator(val_logits, val_y)

    train_logits, train_y = evaluate_logits(model, train_loader, device)
    test_logits, test_y = evaluate_logits(model, test_loader, device)

    train_prob = calibrated_probabilities(train_logits, calibrator)
    val_prob = calibrated_probabilities(val_logits, calibrator)
    test_prob = calibrated_probabilities(test_logits, calibrator)
    selected_threshold, threshold_selection, threshold_grid = select_decision_threshold(
        y_val=val_y,
        val_probabilities=val_prob,
        args=args,
    )

    metrics = {
        "train": compute_metrics(train_y, train_prob, selected_threshold),
        "val": compute_metrics(val_y, val_prob, selected_threshold),
        "test": compute_metrics(test_y, test_prob, selected_threshold),
        "threshold_selection": threshold_selection,
        "event_definition": {
            "direction": args.event_direction,
            "threshold": args.event_threshold,
            "prediction_days": args.prediction_days,
            "prediction_horizon_bars": prediction_horizon_bars,
            "sample_stride_bars": args.sample_stride_bars,
            "return_mode": args.return_mode,
            "down_means": "any selected future return in the horizon <= -threshold",
            "up_means": "any selected future return in the horizon >= threshold",
        },
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / "gap_event_lstm.pt"
    metrics_path = out_dir / "metrics.json"
    predictions_path = out_dir / "test_predictions.csv"
    threshold_grid_path = out_dir / "threshold_grid.csv"

    save_checkpoint(
        path=str(checkpoint_path),
        model=model.cpu(),
        data_config=data_config,
        model_config=model_config,
        train_config=train_config,
        feature_cols=feature_cols,
        scaler=scaler,
        calibrator=calibrator,
        history=history,
        metrics=metrics,
    )

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    threshold_grid.to_csv(threshold_grid_path, index=False)

    write_predictions_csv(
        path=str(predictions_path),
        sample_info=split["sample_info_test"],
        y_true=y_test,
        probabilities=test_prob,
        decision_threshold=selected_threshold,
    )

    print("\nMetriken:", flush=True)
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    print(f"\nGewählter Threshold: {selected_threshold:.6f} ({args.threshold_mode})", flush=True)

    print("\nGespeichert:", flush=True)
    print(f"  Checkpoint: {checkpoint_path}", flush=True)
    print(f"  Metriken:   {metrics_path}", flush=True)
    print(f"  Thresholds: {threshold_grid_path}", flush=True)
    print(f"  Test-Preds: {predictions_path}", flush=True)


def walk_forward_command(args: argparse.Namespace) -> None:
    prediction_horizon_bars = resolve_prediction_horizon_bars(
        interval=args.interval,
        prediction_days=args.prediction_days,
        horizon_bars=args.horizon_bars,
    )

    if args.train_years <= 0:
        raise ValueError("--train-years muss strikt positiv sein.")
    if args.test_months <= 0:
        raise ValueError("--test-months muss strikt positiv sein.")
    if args.step_months <= 0:
        raise ValueError("--step-months muss strikt positiv sein.")

    data_config = build_data_config_from_args(args, prediction_horizon_bars)
    train_config = build_train_config_from_args(args)

    if args.sequence_hours <= 0:
        raise ValueError("--sequence-hours muss strikt positiv sein.")
    if args.event_threshold <= 0:
        raise ValueError("--event-threshold muss strikt positiv sein.")

    set_seed(args.seed)
    device = resolve_device(args.device)
    prepared = prepare_dataset(args.data, data_config)

    X = prepared["X"]
    y = prepared["y"]
    dates = pd.DatetimeIndex(prepared["dates"])
    sample_info = prepared["sample_info"]
    feature_cols = prepared["feature_cols"]

    interval_delta = _interval_to_timedelta(args.interval)
    if interval_delta is None:
        raise ValueError("Aus --interval konnte keine Bar-Dauer abgeleitet werden.")

    horizon_delta = interval_delta * int(prediction_horizon_bars)
    purge_samples = int(math.ceil(prediction_horizon_bars / max(1, int(args.sample_stride_bars))))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Walk-Forward LSTM:", flush=True)
    print(f"  Datenquelle: {args.data}", flush=True)
    print(f"  Symbol/Intervall: {args.symbol}/{args.interval}", flush=True)
    print(f"  Samples gesamt: {len(y)} | Event-Rate: {np.mean(y):.6f}", flush=True)
    print(f"  Training je Fold: {args.train_years} Jahre", flush=True)
    print(f"  Test je Fold: {args.test_months} Monat(e)", flush=True)
    print(f"  Step: {args.step_months} Monat(e)", flush=True)
    print(f"  Prognose: {prediction_horizon_bars} Bars ({args.prediction_days:g} Tage), Schwelle={args.event_threshold:g}", flush=True)
    print(f"  Device: {device}", flush=True)

    test_start = pd.Timestamp(dates.min()) + pd.DateOffset(years=int(args.train_years))
    last_date = pd.Timestamp(dates.max())
    fold_number = 0
    attempted_folds = 0
    fold_rows: List[Dict[str, Any]] = []
    skipped_rows: List[Dict[str, Any]] = []
    prediction_frames: List[pd.DataFrame] = []
    threshold_grid_frames: List[pd.DataFrame] = []
    last_result: Optional[Dict[str, Any]] = None

    while test_start <= last_date:
        attempted_folds += 1
        test_end = pd.Timestamp(test_start) + pd.DateOffset(months=int(args.test_months))
        train_start = pd.Timestamp(test_start) - pd.DateOffset(years=int(args.train_years))
        train_label_end = pd.Timestamp(test_start) - horizon_delta

        train_window_idx = np.flatnonzero((dates >= train_start) & (dates < train_label_end))
        test_idx = np.flatnonzero((dates >= test_start) & (dates < test_end))

        skip_reason: Optional[str] = None

        if len(train_window_idx) < int(args.min_train_samples):
            skip_reason = "too_few_train_samples"
        elif len(test_idx) < int(args.min_test_samples):
            skip_reason = "too_few_test_samples"
        else:
            n_val = max(int(args.min_val_samples), int(math.floor(len(train_window_idx) * args.val_frac)))
            train_end_pos = len(train_window_idx) - n_val - purge_samples

            if n_val <= 0 or train_end_pos <= 0:
                skip_reason = "too_few_samples_after_validation_purge"
            else:
                train_idx = train_window_idx[:train_end_pos]
                val_idx = train_window_idx[-n_val:]

                if len(train_idx) < int(args.min_train_samples):
                    skip_reason = "too_few_train_samples_after_split"
                elif len(val_idx) < int(args.min_val_samples):
                    skip_reason = "too_few_val_samples_after_split"
                elif len(np.unique(y[train_idx])) < 2:
                    skip_reason = "train_split_single_class"

        if skip_reason is not None:
            skipped_rows.append(
                {
                    "attempt": attempted_folds,
                    "test_start": str(test_start),
                    "test_end": str(test_end),
                    "train_start": str(train_start),
                    "train_label_end": str(train_label_end),
                    "train_samples": int(len(train_window_idx)),
                    "test_samples": int(len(test_idx)),
                    "skip_reason": skip_reason,
                }
            )
            print(f"  Fold-Versuch {attempted_folds}: übersprungen ({skip_reason})", flush=True)
            test_start = test_start + pd.DateOffset(months=int(args.step_months))
            continue

        fold_number += 1
        print(
            f"\nFold {fold_number}: train {train_start.date()} bis {train_label_end.date()} "
            f"({len(train_idx)} train / {len(val_idx)} val), "
            f"test {test_start.date()} bis {test_end.date()} ({len(test_idx)} samples)",
            flush=True,
        )

        result = fit_lstm_for_splits(
            X_train_raw=X[train_idx],
            y_train=y[train_idx],
            X_val_raw=X[val_idx],
            y_val=y[val_idx],
            X_test_raw=X[test_idx],
            y_test=y[test_idx],
            feature_cols=feature_cols,
            args=args,
            train_config=train_config,
            device=device,
        )

        test_prob = result["test_prob"]
        test_y = result["test_y"]
        selected_threshold = float(result["selected_threshold"])
        fold_predictions = predictions_frame(
            sample_info=sample_info.iloc[test_idx],
            y_true=test_y,
            probabilities=test_prob,
            decision_threshold=selected_threshold,
            fold_number=fold_number,
        )
        fold_predictions.insert(1, "test_window_start", str(test_start))
        fold_predictions.insert(2, "test_window_end", str(test_end))
        fold_predictions.insert(3, "selected_threshold", selected_threshold)
        prediction_frames.append(fold_predictions)
        threshold_grid = result["threshold_grid"].copy()
        threshold_grid.insert(0, "fold", fold_number)
        threshold_grid.insert(1, "test_window_start", str(test_start))
        threshold_grid.insert(2, "test_window_end", str(test_end))
        threshold_grid_frames.append(threshold_grid)

        metrics = result["metrics"]
        test_metrics = metrics["test"]
        cm = test_metrics["confusion_matrix"]
        episode_metrics = evaluate_event_episodes(
            predictions=fold_predictions,
            interval=args.interval,
            horizon_bars=prediction_horizon_bars,
        )
        fold_row: Dict[str, Any] = {
            "fold": fold_number,
            "test_start": str(test_start),
            "test_end": str(test_end),
            "train_start": str(train_start),
            "train_label_end": str(train_label_end),
            "train_samples": int(len(train_idx)),
            "val_samples": int(len(val_idx)),
            "test_samples": int(len(test_idx)),
            "train_event_rate": float(np.mean(y[train_idx])),
            "val_event_rate": float(np.mean(y[val_idx])),
            "test_event_rate": float(np.mean(test_y)),
            "selected_threshold": selected_threshold,
            "threshold_mode": args.threshold_mode,
            "threshold_selection_reason": result["threshold_selection"]["selection_reason"],
            "tn": cm["tn"],
            "fp": cm["fp"],
            "fn": cm["fn"],
            "tp": cm["tp"],
        }
        fold_row.update(flatten_metric_row("test", test_metrics))
        fold_row.update({f"episode_{key}": value for key, value in episode_metrics.items()})
        fold_rows.append(fold_row)
        last_result = result

        print(
            f"  Test: event_rate={fold_row['test_event_rate']:.4f}, "
            f"mean_prob={test_metrics['mean_probability']:.4f}, "
            f"F1={test_metrics['f1']:.4f}, "
            f"threshold={selected_threshold:.4f}, "
            f"CM(tn/fp/fn/tp)={cm['tn']}/{cm['fp']}/{cm['fn']}/{cm['tp']}",
            flush=True,
        )

        if args.max_folds is not None and fold_number >= int(args.max_folds):
            break

        test_start = test_start + pd.DateOffset(months=int(args.step_months))

    if not prediction_frames:
        raise ValueError("Keine Walk-Forward-Folds konnten trainiert werden.")

    predictions = pd.concat(prediction_frames, ignore_index=True)
    fold_summary = pd.DataFrame(fold_rows)
    aggregate_metrics = compute_metrics_from_predictions(
        predictions["event"].to_numpy(dtype=int),
        predictions["event_probability"].to_numpy(dtype=float),
        predictions["predicted_event"].to_numpy(dtype=int),
    )
    aggregate_cm = aggregate_metrics["confusion_matrix"]
    aggregate_episode_metrics = evaluate_event_episodes(
        predictions=predictions,
        interval=args.interval,
        horizon_bars=prediction_horizon_bars,
    )

    predictions_path = out_dir / "walk_forward_predictions.csv"
    folds_path = out_dir / "walk_forward_folds.csv"
    confusion_path = out_dir / "walk_forward_confusion_matrix.csv"
    threshold_grid_path = out_dir / "walk_forward_threshold_grid.csv"
    episode_path = out_dir / "walk_forward_event_episodes.csv"
    metrics_path = out_dir / "walk_forward_metrics.json"
    checkpoint_path = out_dir / "gap_event_lstm_last_fold.pt"

    predictions.to_csv(predictions_path, index=False)
    fold_summary.to_csv(folds_path, index=False)
    if threshold_grid_frames:
        pd.concat(threshold_grid_frames, ignore_index=True).to_csv(threshold_grid_path, index=False)

    confusion_rows = [
        {
            "fold": row["fold"],
            "tn": row["tn"],
            "fp": row["fp"],
            "fn": row["fn"],
            "tp": row["tp"],
        }
        for row in fold_rows
    ]
    confusion_rows.append(
        {
            "fold": "aggregate",
            "tn": aggregate_cm["tn"],
            "fp": aggregate_cm["fp"],
            "fn": aggregate_cm["fn"],
            "tp": aggregate_cm["tp"],
        }
    )
    pd.DataFrame(confusion_rows).to_csv(confusion_path, index=False)
    episode_rows = [
        {"fold": row["fold"], **{key[len("episode_"):]: value for key, value in row.items() if key.startswith("episode_")}}
        for row in fold_rows
    ]
    episode_rows.append({"fold": "aggregate", **aggregate_episode_metrics})
    pd.DataFrame(episode_rows).to_csv(episode_path, index=False)

    metrics_payload = {
        "params": {
            "train_years": args.train_years,
            "test_months": args.test_months,
            "step_months": args.step_months,
            "event_threshold": args.event_threshold,
            "prediction_days": args.prediction_days,
            "prediction_horizon_bars": prediction_horizon_bars,
            "return_mode": args.return_mode,
            "decision_threshold": args.decision_threshold,
            "threshold_mode": args.threshold_mode,
            "target_recall": args.target_recall,
            "top_rate": args.top_rate,
            "max_alert_rate": args.max_alert_rate,
            "loss_type": args.loss_type,
            "focal_gamma": args.focal_gamma,
        },
        "aggregate": aggregate_metrics,
        "aggregate_event_episodes": aggregate_episode_metrics,
        "folds": fold_rows,
        "skipped_folds": skipped_rows,
    }
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, indent=2, ensure_ascii=False)

    if last_result is not None:
        save_checkpoint(
            path=str(checkpoint_path),
            model=last_result["model"].cpu(),
            data_config=data_config,
            model_config=last_result["model_config"],
            train_config=train_config,
            feature_cols=feature_cols,
            scaler=last_result["scaler"],
            calibrator=last_result["calibrator"],
            history=last_result["history"],
            metrics={
                "walk_forward_last_fold": fold_rows[-1],
                "walk_forward_aggregate": aggregate_metrics,
            },
        )

    print("\nWalk-Forward abgeschlossen:", flush=True)
    print(f"  Erfolgreiche Folds: {len(fold_rows)}", flush=True)
    print(f"  Aggregate CM(tn/fp/fn/tp): {aggregate_cm['tn']}/{aggregate_cm['fp']}/{aggregate_cm['fn']}/{aggregate_cm['tp']}", flush=True)
    print(
        f"  Event-Episoden hit/missed: "
        f"{aggregate_episode_metrics['hit_event_episodes']}/{aggregate_episode_metrics['missed_event_episodes']}",
        flush=True,
    )
    print(f"  Predictions: {predictions_path}", flush=True)
    print(f"  Fold-Summary: {folds_path}", flush=True)
    print(f"  Confusion Matrix: {confusion_path}", flush=True)
    print(f"  Threshold Grid: {threshold_grid_path}", flush=True)
    print(f"  Event-Episoden: {episode_path}", flush=True)
    print(f"  Metriken: {metrics_path}", flush=True)
    print(f"  Letzter Checkpoint: {checkpoint_path}", flush=True)


def validate_walk_forward_like_args(args: argparse.Namespace) -> None:
    if args.train_years <= 0:
        raise ValueError("--train-years muss strikt positiv sein.")
    if args.test_months <= 0:
        raise ValueError("--test-months muss strikt positiv sein.")
    if args.step_months <= 0:
        raise ValueError("--step-months muss strikt positiv sein.")
    if getattr(args, "sequence_hours", DEFAULT_SEQUENCE_BARS) <= 0:
        raise ValueError("--sequence-hours muss strikt positiv sein.")
    if args.event_threshold <= 0:
        raise ValueError("--event-threshold muss strikt positiv sein.")
    if not 0.0 < float(args.val_frac) < 1.0:
        raise ValueError("--val-frac muss im Intervall (0, 1) liegen.")
    if args.min_train_samples <= 0 or args.min_val_samples <= 0 or args.min_test_samples <= 0:
        raise ValueError("--min-*-samples muessen strikt positiv sein.")


def walk_forward_params_payload(args: argparse.Namespace, prediction_horizon_bars: int) -> Dict[str, Any]:
    return {
        "data": args.data,
        "symbol": args.symbol,
        "interval": args.interval,
        "sequence_hours": args.sequence_hours,
        "train_years": args.train_years,
        "test_months": args.test_months,
        "step_months": args.step_months,
        "event_threshold": args.event_threshold,
        "event_direction": args.event_direction,
        "prediction_days": args.prediction_days,
        "prediction_horizon_bars": prediction_horizon_bars,
        "return_mode": args.return_mode,
        "sample_stride_bars": args.sample_stride_bars,
        "decision_threshold": args.decision_threshold,
        "threshold_mode": args.threshold_mode,
        "target_recall": args.target_recall,
        "top_rate": args.top_rate,
        "max_alert_rate": args.max_alert_rate,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "grad_clip_norm": args.grad_clip_norm,
        "loss_type": args.loss_type,
        "focal_gamma": args.focal_gamma,
        "seed": args.seed,
    }


def parse_csv_options(raw: str, name: str) -> List[str]:
    values = [part.strip() for part in str(raw).split(",") if part.strip()]
    if not values:
        raise ValueError(f"{name} darf nicht leer sein.")
    return values


def parse_int_options(raw: str, name: str, min_value: int = 1) -> List[int]:
    values = [int(value) for value in parse_csv_options(raw, name)]
    if any(value < min_value for value in values):
        raise ValueError(f"{name} enthaelt Werte kleiner als {min_value}.")
    return values


def parse_float_options(
    raw: str,
    name: str,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
) -> List[float]:
    values = [float(value) for value in parse_csv_options(raw, name)]

    for value in values:
        if min_value is not None:
            if value < min_value or (not min_inclusive and value <= min_value):
                raise ValueError(f"{name} enthaelt einen Wert unterhalb der erlaubten Untergrenze.")
        if max_value is not None:
            if value > max_value or (not max_inclusive and value >= max_value):
                raise ValueError(f"{name} enthaelt einen Wert oberhalb der erlaubten Obergrenze.")

    return values


def parse_choice_options(raw: str, name: str, choices: Sequence[str]) -> List[str]:
    values = parse_csv_options(raw, name)
    allowed = set(choices)
    invalid = [value for value in values if value not in allowed]
    if invalid:
        raise ValueError(f"{name} enthaelt ungueltige Werte: {', '.join(invalid)}.")
    return values


def build_hpo_search_space(args: argparse.Namespace) -> Dict[str, List[Any]]:
    return {
        "sequence_hours": parse_int_options(args.hpo_sequence_bars, "--hpo-sequence-bars"),
        "hidden_dim": parse_int_options(args.hpo_hidden_dims, "--hpo-hidden-dims"),
        "num_layers": parse_int_options(args.hpo_num_layers, "--hpo-num-layers"),
        "dropout": parse_float_options(args.hpo_dropouts, "--hpo-dropouts", 0.0, 1.0, True, False),
        "batch_size": parse_int_options(args.hpo_batch_sizes, "--hpo-batch-sizes"),
        "learning_rate": parse_float_options(args.hpo_learning_rates, "--hpo-learning-rates", 0.0, None, False),
        "weight_decay": parse_float_options(args.hpo_weight_decays, "--hpo-weight-decays", 0.0, None),
        "threshold_mode": parse_choice_options(
            args.hpo_threshold_modes,
            "--hpo-threshold-modes",
            ["fixed", "best-f1", "best-f2", "target-recall", "top-rate"],
        ),
        "decision_threshold": parse_float_options(args.hpo_decision_thresholds, "--hpo-decision-thresholds", 0.0, 1.0),
        "target_recall": parse_float_options(args.hpo_target_recalls, "--hpo-target-recalls", 0.0, 1.0),
        "top_rate": parse_float_options(args.hpo_top_rates, "--hpo-top-rates", 0.0, 1.0, False),
        "max_alert_rate": parse_float_options(args.hpo_max_alert_rates, "--hpo-max-alert-rates", 0.0, 1.0, False),
        "loss_type": parse_choice_options(args.hpo_loss_types, "--hpo-loss-types", ["weighted-bce", "focal"]),
        "focal_gamma": parse_float_options(args.hpo_focal_gammas, "--hpo-focal-gammas", 0.0, None),
    }


def sample_hpo_params(search_space: Dict[str, List[Any]], rng: random.Random) -> Dict[str, Any]:
    return {key: rng.choice(values) for key, values in search_space.items()}


def suggest_hpo_params(trial: Any, search_space: Dict[str, List[Any]]) -> Dict[str, Any]:
    return {
        key: trial.suggest_categorical(key, values)
        for key, values in search_space.items()
    }


def hpo_period_from_prepared(prepared: Dict[str, Any]) -> Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    ohlcv_index = pd.DatetimeIndex(prepared["ohlcv"].index)
    if len(ohlcv_index) == 0:
        raise ValueError("Die Datenquelle enthaelt keine OHLCV-Zeilen.")

    full_start = pd.Timestamp(ohlcv_index.min())
    full_end = pd.Timestamp(ohlcv_index.max())
    hpo_end = full_end

    return full_start, hpo_end, full_end


def run_hpo_walk_forward_trial(
    args: argparse.Namespace,
    prepared: Dict[str, Any],
    prediction_horizon_bars: int,
    train_config: TrainConfig,
    device: torch.device,
    hpo_end: pd.Timestamp,
    log_progress: bool = False,
) -> Dict[str, Any]:
    X = prepared["X"]
    y = prepared["y"]
    dates = pd.DatetimeIndex(prepared["dates"])
    sample_info = prepared["sample_info"]
    feature_cols = prepared["feature_cols"]

    interval_delta = _interval_to_timedelta(args.interval)
    if interval_delta is None:
        raise ValueError("Aus --interval konnte keine Bar-Dauer abgeleitet werden.")

    horizon_delta = interval_delta * int(prediction_horizon_bars)
    purge_samples = int(math.ceil(prediction_horizon_bars / max(1, int(args.sample_stride_bars))))

    test_start = pd.Timestamp(dates.min()) + pd.DateOffset(years=int(args.train_years))
    last_date = min(pd.Timestamp(dates.max()), pd.Timestamp(hpo_end))
    fold_number = 0
    attempted_folds = 0
    fold_rows: List[Dict[str, Any]] = []
    skipped_rows: List[Dict[str, Any]] = []
    prediction_frames: List[pd.DataFrame] = []
    threshold_grid_frames: List[pd.DataFrame] = []

    while test_start <= last_date:
        test_end = pd.Timestamp(test_start) + pd.DateOffset(months=int(args.test_months))

        attempted_folds += 1
        train_start = pd.Timestamp(test_start) - pd.DateOffset(years=int(args.train_years))
        train_label_end = pd.Timestamp(test_start) - horizon_delta

        train_window_idx = np.flatnonzero((dates >= train_start) & (dates < train_label_end))
        test_idx = np.flatnonzero((dates >= test_start) & (dates < test_end) & (dates <= last_date))
        reported_test_end = min(pd.Timestamp(test_end), last_date)

        skip_reason: Optional[str] = None

        if len(train_window_idx) < int(args.min_train_samples):
            skip_reason = "too_few_train_samples"
        elif len(test_idx) < int(args.min_test_samples):
            skip_reason = "too_few_test_samples"
        else:
            n_val = max(int(args.min_val_samples), int(math.floor(len(train_window_idx) * args.val_frac)))
            train_end_pos = len(train_window_idx) - n_val - purge_samples

            if n_val <= 0 or train_end_pos <= 0:
                skip_reason = "too_few_samples_after_validation_purge"
            else:
                train_idx = train_window_idx[:train_end_pos]
                val_idx = train_window_idx[-n_val:]

                if len(train_idx) < int(args.min_train_samples):
                    skip_reason = "too_few_train_samples_after_split"
                elif len(val_idx) < int(args.min_val_samples):
                    skip_reason = "too_few_val_samples_after_split"
                elif len(np.unique(y[train_idx])) < 2:
                    skip_reason = "train_split_single_class"

        if skip_reason is not None:
            skipped_rows.append(
                {
                    "attempt": attempted_folds,
                    "test_start": str(test_start),
                    "test_end": str(reported_test_end),
                    "train_start": str(train_start),
                    "train_label_end": str(train_label_end),
                    "train_samples": int(len(train_window_idx)),
                    "test_samples": int(len(test_idx)),
                    "skip_reason": skip_reason,
                }
            )
            if log_progress:
                print(f"    Fold-Versuch {attempted_folds}: uebersprungen ({skip_reason})", flush=True)
            test_start = test_start + pd.DateOffset(months=int(args.step_months))
            continue

        fold_number += 1
        if log_progress:
            print(
                f"    Fold {fold_number}: train {train_start.date()} bis {train_label_end.date()}, "
                f"test {test_start.date()} bis {reported_test_end.date()}",
                flush=True,
            )

        result = fit_lstm_for_splits(
            X_train_raw=X[train_idx],
            y_train=y[train_idx],
            X_val_raw=X[val_idx],
            y_val=y[val_idx],
            X_test_raw=X[test_idx],
            y_test=y[test_idx],
            feature_cols=feature_cols,
            args=args,
            train_config=train_config,
            device=device,
        )

        test_prob = result["test_prob"]
        test_y = result["test_y"]
        selected_threshold = float(result["selected_threshold"])
        fold_predictions = predictions_frame(
            sample_info=sample_info.iloc[test_idx],
            y_true=test_y,
            probabilities=test_prob,
            decision_threshold=selected_threshold,
            fold_number=fold_number,
        )
        fold_predictions.insert(1, "test_window_start", str(test_start))
        fold_predictions.insert(2, "test_window_end", str(reported_test_end))
        fold_predictions.insert(3, "selected_threshold", selected_threshold)
        prediction_frames.append(fold_predictions)

        threshold_grid = result["threshold_grid"].copy()
        threshold_grid.insert(0, "fold", fold_number)
        threshold_grid.insert(1, "test_window_start", str(test_start))
        threshold_grid.insert(2, "test_window_end", str(reported_test_end))
        threshold_grid_frames.append(threshold_grid)

        test_metrics = result["metrics"]["test"]
        cm = test_metrics["confusion_matrix"]
        episode_metrics = evaluate_event_episodes(
            predictions=fold_predictions,
            interval=args.interval,
            horizon_bars=prediction_horizon_bars,
        )
        fold_row: Dict[str, Any] = {
            "fold": fold_number,
            "test_start": str(test_start),
            "test_end": str(reported_test_end),
            "train_start": str(train_start),
            "train_label_end": str(train_label_end),
            "train_samples": int(len(train_idx)),
            "val_samples": int(len(val_idx)),
            "test_samples": int(len(test_idx)),
            "train_event_rate": float(np.mean(y[train_idx])),
            "val_event_rate": float(np.mean(y[val_idx])),
            "test_event_rate": float(np.mean(test_y)),
            "selected_threshold": selected_threshold,
            "threshold_mode": args.threshold_mode,
            "threshold_selection_reason": result["threshold_selection"]["selection_reason"],
            "tn": cm["tn"],
            "fp": cm["fp"],
            "fn": cm["fn"],
            "tp": cm["tp"],
        }
        fold_row.update(flatten_metric_row("test", test_metrics))
        fold_row.update({f"episode_{key}": value for key, value in episode_metrics.items()})
        fold_rows.append(fold_row)

        if args.max_folds is not None and fold_number >= int(args.max_folds):
            break

        test_start = test_start + pd.DateOffset(months=int(args.step_months))

    if not prediction_frames:
        raise ValueError("Keine HPO-Walk-Forward-Folds konnten trainiert werden.")

    predictions = pd.concat(prediction_frames, ignore_index=True)
    fold_summary = pd.DataFrame(fold_rows)
    threshold_grid_summary = pd.concat(threshold_grid_frames, ignore_index=True)
    aggregate_metrics = compute_metrics_from_predictions(
        predictions["event"].to_numpy(dtype=int),
        predictions["event_probability"].to_numpy(dtype=float),
        predictions["predicted_event"].to_numpy(dtype=int),
    )
    aggregate_cm = aggregate_metrics["confusion_matrix"]
    aggregate_episode_metrics = evaluate_event_episodes(
        predictions=predictions,
        interval=args.interval,
        horizon_bars=prediction_horizon_bars,
    )
    confusion_rows = [
        {"fold": row["fold"], "tn": row["tn"], "fp": row["fp"], "fn": row["fn"], "tp": row["tp"]}
        for row in fold_rows
    ]
    confusion_rows.append(
        {
            "fold": "aggregate",
            "tn": aggregate_cm["tn"],
            "fp": aggregate_cm["fp"],
            "fn": aggregate_cm["fn"],
            "tp": aggregate_cm["tp"],
        }
    )
    episode_rows = [
        {"fold": row["fold"], **{key[len("episode_"):]: value for key, value in row.items() if key.startswith("episode_")}}
        for row in fold_rows
    ]
    episode_rows.append({"fold": "aggregate", **aggregate_episode_metrics})

    return {
        "predictions": predictions,
        "fold_summary": fold_summary,
        "threshold_grid": threshold_grid_summary,
        "confusion": pd.DataFrame(confusion_rows),
        "event_episodes": pd.DataFrame(episode_rows),
        "aggregate_metrics": aggregate_metrics,
        "aggregate_event_episodes": aggregate_episode_metrics,
        "fold_rows": fold_rows,
        "skipped_rows": skipped_rows,
        "attempted_folds": attempted_folds,
    }


def write_hpo_best_outputs(result: Dict[str, Any], out_dir: Path) -> Dict[str, Path]:
    paths = {
        "predictions": out_dir / "hpo_best_predictions.csv",
        "folds": out_dir / "hpo_best_folds.csv",
        "confusion": out_dir / "hpo_best_confusion_matrix.csv",
        "threshold_grid": out_dir / "hpo_best_threshold_grid.csv",
        "event_episodes": out_dir / "hpo_best_event_episodes.csv",
    }
    result["predictions"].to_csv(paths["predictions"], index=False)
    result["fold_summary"].to_csv(paths["folds"], index=False)
    result["confusion"].to_csv(paths["confusion"], index=False)
    result["threshold_grid"].to_csv(paths["threshold_grid"], index=False)
    result["event_episodes"].to_csv(paths["event_episodes"], index=False)
    return paths


def hpo_command(args: argparse.Namespace) -> None:
    if optuna is None:
        raise ImportError(
            "Dieses Skript benoetigt Optuna fuer die HPO. Installiere es z.B. mit: pip install optuna"
        )
    if args.hpo_trials <= 0:
        raise ValueError("--hpo-trials muss strikt positiv sein.")

    prediction_horizon_bars = resolve_prediction_horizon_bars(
        interval=args.interval,
        prediction_days=args.prediction_days,
        horizon_bars=args.horizon_bars,
    )
    validate_walk_forward_like_args(args)
    search_space = build_hpo_search_space(args)

    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trials_path = out_dir / "hpo_trials.csv"
    optuna_trials_path = out_dir / "hpo_optuna_trials.csv"

    print("HPO fuer Gap-Event-LSTM:", flush=True)
    print("  Optimizer: Optuna TPESampler", flush=True)
    print("  Objective: pooled F1 ueber alle HPO-Walk-Forward-Predictions", flush=True)
    print("  Zeitraum: ganzer verfuegbarer OHLCV-Zeitraum", flush=True)
    print("  Hinweis: Das ist bewusst nicht streng out-of-sample fuer die Hyperparameterwahl.", flush=True)
    print(f"  Trials: {args.hpo_trials}", flush=True)
    print(f"  Device: {device}", flush=True)

    trial_rows: List[Dict[str, Any]] = []
    best_key: Optional[Tuple[float, float, float]] = None
    best_result: Optional[Dict[str, Any]] = None
    best_args: Optional[argparse.Namespace] = None
    best_params: Optional[Dict[str, Any]] = None
    best_trial_number: Optional[int] = None
    best_hpo_period: Optional[Dict[str, str]] = None
    best_prediction_horizon_bars = prediction_horizon_bars

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=int(args.hpo_seed))
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name="gap_event_lstm_hpo",
    )

    def objective(trial: Any) -> float:
        nonlocal best_key
        nonlocal best_result
        nonlocal best_args
        nonlocal best_params
        nonlocal best_trial_number
        nonlocal best_hpo_period
        nonlocal best_prediction_horizon_bars

        trial_number = int(trial.number) + 1
        params = suggest_hpo_params(trial, search_space)
        trial_args = argparse.Namespace(**vars(args))
        for key, value in params.items():
            setattr(trial_args, key, value)
        trial_args.max_folds = args.hpo_max_folds
        trial_args.seed = int(args.seed) + trial_number - 1

        row: Dict[str, Any] = {
            "trial": trial_number,
            "status": "ok",
            "seed": trial_args.seed,
        }
        row.update({f"param_{key}": value for key, value in params.items()})

        try:
            set_seed(trial_args.seed)
            trial_prediction_horizon_bars = resolve_prediction_horizon_bars(
                interval=trial_args.interval,
                prediction_days=trial_args.prediction_days,
                horizon_bars=trial_args.horizon_bars,
            )
            data_config = build_data_config_from_args(trial_args, trial_prediction_horizon_bars)
            train_config = build_train_config_from_args(trial_args)
            prepared = prepare_dataset(trial_args.data, data_config)
            full_start, hpo_end, full_end = hpo_period_from_prepared(prepared)

            result = run_hpo_walk_forward_trial(
                args=trial_args,
                prepared=prepared,
                prediction_horizon_bars=trial_prediction_horizon_bars,
                train_config=train_config,
                device=device,
                hpo_end=hpo_end,
                log_progress=False,
            )

            aggregate_metrics = result["aggregate_metrics"]
            aggregate_cm = aggregate_metrics["confusion_matrix"]
            objective_f1 = float(aggregate_metrics["f1"])
            precision = float(aggregate_metrics["precision"])
            recall = float(aggregate_metrics["recall"])
            candidate_key = (objective_f1, recall, precision)
            trial.report(objective_f1, step=0)
            trial.set_user_attr("precision", precision)
            trial.set_user_attr("recall", recall)
            trial.set_user_attr("folds", len(result["fold_rows"]))
            trial.set_user_attr("tn", aggregate_cm["tn"])
            trial.set_user_attr("fp", aggregate_cm["fp"])
            trial.set_user_attr("fn", aggregate_cm["fn"])
            trial.set_user_attr("tp", aggregate_cm["tp"])

            row.update(
                {
                    "objective_f1": objective_f1,
                    "aggregate_precision": precision,
                    "aggregate_recall": recall,
                    "aggregate_positive_rate": aggregate_metrics["positive_rate"],
                    "aggregate_predicted_positive_rate": aggregate_metrics["predicted_positive_rate"],
                    "folds": len(result["fold_rows"]),
                    "hpo_period_start": str(full_start),
                    "hpo_period_end": str(hpo_end),
                    "full_data_start": str(full_start),
                    "full_data_end": str(full_end),
                    "hpo_uses_full_period": True,
                    "tn": aggregate_cm["tn"],
                    "fp": aggregate_cm["fp"],
                    "fn": aggregate_cm["fn"],
                    "tp": aggregate_cm["tp"],
                }
            )
            row.update(flatten_metric_row("aggregate", aggregate_metrics))

            if best_key is None or candidate_key > best_key:
                best_key = candidate_key
                best_result = result
                best_args = trial_args
                best_params = params
                best_trial_number = trial_number
                best_prediction_horizon_bars = trial_prediction_horizon_bars
                best_hpo_period = {
                    "full_start": str(full_start),
                    "hpo_period_end": str(hpo_end),
                    "full_end": str(full_end),
                    "uses_full_period": True,
                }

            print(
                f"  Trial {trial_number}/{args.hpo_trials}: "
                f"F1={objective_f1:.4f}, precision={precision:.4f}, recall={recall:.4f}, "
                f"folds={len(result['fold_rows'])}, params={params}",
                flush=True,
            )
            value = objective_f1
        except Exception as exc:
            row["status"] = "failed"
            row["error"] = str(exc)
            print(f"  Trial {trial_number}/{args.hpo_trials}: failed ({exc})", flush=True)
            value = -1.0

        trial_rows.append(row)
        pd.DataFrame(trial_rows).to_csv(trials_path, index=False)
        return value

    study.optimize(objective, n_trials=int(args.hpo_trials), show_progress_bar=False)

    try:
        study.trials_dataframe().to_csv(optuna_trials_path, index=False)
    except Exception as exc:
        warnings.warn(
            f"Optuna-Trials konnten nicht als DataFrame gespeichert werden: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )

    if best_result is None or best_args is None or best_params is None or best_key is None:
        raise ValueError("HPO konnte keinen gueltigen Trial abschliessen.")

    output_paths = write_hpo_best_outputs(best_result, out_dir)
    best_metrics_path = out_dir / "hpo_best_metrics.json"
    best_params_path = out_dir / "hpo_best_params.json"

    best_metrics_payload = {
        "hpo": {
            "objective": "pooled_f1_across_all_hpo_folds",
            "optimizer": "optuna",
            "sampler": "TPESampler",
            "trial": best_trial_number,
            "optuna_best_trial_number": int(study.best_trial.number) + 1,
            "optuna_best_value": float(study.best_value),
            "period": best_hpo_period,
            "uses_full_period": True,
            "lookahead_caveat": (
                "Die Hyperparameter werden bewusst ueber den gesamten verfuegbaren Zeitraum optimiert; "
                "das ist nicht als strikt out-of-sample Backtest zu interpretieren."
            ),
            "hpo_trials": args.hpo_trials,
            "hpo_seed": args.hpo_seed,
            "search_space": search_space,
        },
        "params": walk_forward_params_payload(best_args, best_prediction_horizon_bars),
        "aggregate": best_result["aggregate_metrics"],
        "aggregate_event_episodes": best_result["aggregate_event_episodes"],
        "folds": best_result["fold_rows"],
        "skipped_folds": best_result["skipped_rows"],
    }
    with best_metrics_path.open("w", encoding="utf-8") as file:
        json.dump(best_metrics_payload, file, indent=2, ensure_ascii=False)

    best_params_payload = {
        "objective": "pooled_f1_across_all_hpo_folds",
        "optimizer": "optuna",
        "sampler": "TPESampler",
        "objective_f1": best_key[0],
        "optuna_best_value": float(study.best_value),
        "optuna_best_trial_number": int(study.best_trial.number) + 1,
        "objective_recall_tiebreaker": best_key[1],
        "objective_precision_tiebreaker": best_key[2],
        "trial": best_trial_number,
        "hpo_period": best_hpo_period,
        "uses_full_period": True,
        "lookahead_caveat": (
            "Die Hyperparameter werden bewusst ueber den gesamten verfuegbaren Zeitraum optimiert; "
            "das ist nicht als strikt out-of-sample Backtest zu interpretieren."
        ),
        "params": best_params,
        "walk_forward_params": walk_forward_params_payload(best_args, best_prediction_horizon_bars),
    }
    with best_params_path.open("w", encoding="utf-8") as file:
        json.dump(best_params_payload, file, indent=2, ensure_ascii=False)

    best_cm = best_result["aggregate_metrics"]["confusion_matrix"]
    print("\nHPO abgeschlossen:", flush=True)
    print(f"  Bester Trial: {best_trial_number}", flush=True)
    print(f"  Pooled F1: {best_key[0]:.6f}", flush=True)
    print(f"  Aggregate CM(tn/fp/fn/tp): {best_cm['tn']}/{best_cm['fp']}/{best_cm['fn']}/{best_cm['tp']}", flush=True)
    print(f"  Trials: {trials_path}", flush=True)
    print(f"  Optuna Trials: {optuna_trials_path}", flush=True)
    print(f"  Beste Parameter: {best_params_path}", flush=True)
    print(f"  Beste Metriken: {best_metrics_path}", flush=True)
    print(f"  Best Predictions: {output_paths['predictions']}", flush=True)
    print(f"  Best Fold-Summary: {output_paths['folds']}", flush=True)
    print(f"  Best Confusion Matrix: {output_paths['confusion']}", flush=True)


def build_latest_feature_sequence(
    path: str,
    checkpoint: Dict[str, Any],
) -> Tuple[np.ndarray, pd.Timestamp]:
    data_config = data_config_from_checkpoint(checkpoint)
    expected_features = list(checkpoint["feature_cols"])

    ohlcv = load_ohlcv_history(path, data_config)
    features, feature_cols = make_bar_features(ohlcv)

    if feature_cols != expected_features:
        raise ValueError(
            "Feature-Spalten stimmen nicht mit dem Checkpoint überein. "
            "Nutze dieselbe Skriptversion und dieselben Spaltenparameter wie beim Training."
        )

    if len(features) < data_config.sequence_hours:
        raise ValueError(
            f"Für Inferenz werden mindestens {data_config.sequence_hours} gültige Feature-Zeilen benötigt."
        )

    sequence = features.tail(data_config.sequence_hours).to_numpy(dtype=np.float32)
    last_timestamp = features.index[-1]

    return sequence[None, :, :], pd.Timestamp(last_timestamp)


def predict_command(args: argparse.Namespace) -> None:
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")

    model_config = ModelConfig(**checkpoint["model_config"])
    data_config = data_config_from_checkpoint(checkpoint)

    scaler = scaler_from_checkpoint(checkpoint)
    calibrator = calibrator_from_checkpoint(checkpoint)

    X_latest, last_timestamp = build_latest_feature_sequence(args.data, checkpoint)
    X_latest = transform_with_standardizer(X_latest, scaler)

    device = resolve_device(args.device)

    model = GapEventLSTM(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    with torch.no_grad():
        xb = torch.as_tensor(X_latest, dtype=torch.float32, device=device)
        logit = model(xb).detach().cpu().numpy()

    probability = float(calibrated_probabilities(logit, calibrator)[0])

    result = {
        "last_input_timestamp": str(last_timestamp),
        "event_probability": probability,
        "event_direction": data_config.event_direction,
        "event_threshold": data_config.event_threshold,
        "return_mode": data_config.return_mode,
        "event_definition": (
            f"any {data_config.return_mode} return in the next {data_config.prediction_horizon_bars} bars <= "
            f"-{data_config.event_threshold}"
            if data_config.event_direction == "down"
            else (
                f"any {data_config.return_mode} return in the next {data_config.prediction_horizon_bars} bars >= "
                f"{data_config.event_threshold}"
            )
        ),
        "sequence_hours": data_config.sequence_hours,
        "sequence_bars": data_config.sequence_hours,
        "symbol": data_config.symbol,
        "interval": data_config.interval,
        "prediction_days": data_config.prediction_days,
        "prediction_horizon_bars": data_config.prediction_horizon_bars,
    }

    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


def add_common_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data",
        type=str,
        default=DEFAULT_DB,
        help=f"Lokale SQLite-DB oder CSV mit OHLCV-Daten. Default: {DEFAULT_DB}.",
    )
    parser.add_argument(
        "--data-source",
        choices=["auto", "csv", "sqlite"],
        default="auto",
        help="Datenquellentyp. Default: auto anhand der Dateiendung.",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=DEFAULT_SYMBOL,
        help=f"Symbol fuer SQLite-Filter. Default: {DEFAULT_SYMBOL}.",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default=DEFAULT_INTERVAL,
        help=f"Intervall fuer SQLite-Filter und Plausibilitaetscheck. Default: {DEFAULT_INTERVAL}.",
    )
    parser.add_argument(
        "--timestamp-col",
        type=str,
        default="timestamp",
        help="Zeitstempelspalte fuer CSV. Fallback: date.",
    )
    parser.add_argument("--open-col", type=str, default="open")
    parser.add_argument("--high-col", type=str, default="high")
    parser.add_argument("--low-col", type=str, default="low")
    parser.add_argument("--close-col", type=str, default="close")
    parser.add_argument("--volume-col", type=str, default="volume")
    parser.add_argument(
        "--input-timezone",
        type=str,
        default="UTC",
        help="Zeitzone für naive CSV-Zeitstempel. Default: UTC.",
    )
    parser.add_argument(
        "--market-timezone",
        type=str,
        default="UTC",
        help="Zeitzone fuer Zeitstempel und Kalenderfeatures. Default: UTC.",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LSTM zur Wahrscheinlichkeitsschätzung kurzfristiger Gap-Events aus lokalen OHLCV-Daten."
    )

    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Führt Unit-Tests aus und beendet das Programm.",
    )

    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="Trainiert das LSTM-Modell.")
    add_common_data_args(train_parser)

    train_parser.add_argument(
        "--sequence-hours",
        "--sequence-bars",
        dest="sequence_hours",
        type=int,
        default=DEFAULT_SEQUENCE_BARS,
        help=f"Input-Laenge in OHLCV-Bars. Default: {DEFAULT_SEQUENCE_BARS} fuer 7 Tage 4h-Daten.",
    )
    train_parser.add_argument(
        "--event-threshold",
        type=float,
        default=DEFAULT_EVENT_THRESHOLD,
        help=f"Positive Verlust-/Gewinnschwelle, z.B. 0.03 fuer 3%%. Default: {DEFAULT_EVENT_THRESHOLD}.",
    )
    train_parser.add_argument(
        "--event-direction",
        choices=["down", "up"],
        default="down",
    )
    train_parser.add_argument(
        "--min-hours-per-day",
        type=int,
        default=DEFAULT_MIN_INTRADAY_BARS_PER_DAY,
        help=(
            "Reserviert fuer CSV-/Datenqualitaetschecks. "
            f"Default: {DEFAULT_MIN_INTRADAY_BARS_PER_DAY} fuer 4h-Daten."
        ),
    )
    train_parser.add_argument(
        "--prediction-days",
        type=float,
        default=DEFAULT_PREDICTION_DAYS,
        help=(
            "Prognosehorizont in Tagen. Bei 4h-Daten entsprechen 1d=6 Bars und 2d=12 Bars. "
            f"Default: {DEFAULT_PREDICTION_DAYS:g}."
        ),
    )
    train_parser.add_argument(
        "--horizon-bars",
        type=int,
        default=None,
        help="Explizite Anzahl Zukunfts-Bars. Ueberschreibt --prediction-days.",
    )
    train_parser.add_argument(
        "--return-mode",
        choices=["cumulative", "step"],
        default=DEFAULT_RETURN_MODE,
        help=(
            "cumulative misst Future-Close gegen Cutoff-Close; "
            "step misst einzelne Bar-to-Bar-Returns. Default: cumulative."
        ),
    )
    train_parser.add_argument(
        "--sample-stride-bars",
        type=int,
        default=DEFAULT_SAMPLE_STRIDE_BARS,
        help=f"Abstand der Cutoff-Bars im Trainingsset. Default: {DEFAULT_SAMPLE_STRIDE_BARS}.",
    )
    train_parser.add_argument("--train-frac", type=float, default=0.70)
    train_parser.add_argument("--val-frac", type=float, default=0.15)
    train_parser.add_argument("--hidden-dim", type=int, default=64)
    train_parser.add_argument("--num-layers", type=int, default=2)
    train_parser.add_argument("--dropout", type=float, default=0.20)
    train_parser.add_argument("--batch-size", type=int, default=128)
    train_parser.add_argument("--epochs", type=int, default=50)
    train_parser.add_argument("--patience", type=int, default=8)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--weight-decay", type=float, default=1e-4)
    train_parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    train_parser.add_argument("--decision-threshold", type=float, default=0.50)
    train_parser.add_argument(
        "--threshold-mode",
        choices=["fixed", "best-f1", "best-f2", "target-recall", "top-rate"],
        default=DEFAULT_THRESHOLD_MODE,
        help="Wählt den Klassifikations-Threshold nur auf dem Validation-Split. Default: best-f2.",
    )
    train_parser.add_argument(
        "--threshold-grid",
        type=str,
        default=None,
        help="Kommagetrennte Threshold-Werte. Default: 0.01 bis 0.99.",
    )
    train_parser.add_argument("--target-recall", type=float, default=DEFAULT_TARGET_RECALL)
    train_parser.add_argument("--top-rate", type=float, default=DEFAULT_TOP_RATE)
    train_parser.add_argument(
        "--max-alert-rate",
        type=float,
        default=DEFAULT_MAX_ALERT_RATE,
        help="Maximaler Validation-Anteil positiver Signale bei automatischer Threshold-Wahl. Default: 0.30.",
    )
    train_parser.add_argument(
        "--loss-type",
        choices=["weighted-bce", "focal"],
        default=DEFAULT_LOSS_TYPE,
        help="Loss-Funktion für seltene Events. Default: focal.",
    )
    train_parser.add_argument("--focal-gamma", type=float, default=DEFAULT_FOCAL_GAMMA)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
    )
    train_parser.add_argument(
        "--verbose-epochs",
        action="store_true",
        help="Gibt train_loss/val_loss pro Epoch aus. Default: aus.",
    )
    train_parser.add_argument("--out-dir", type=str, default=DEFAULT_OUTPUT_DIR)

    walk_parser = subparsers.add_parser(
        "walk-forward",
        help="Trainiert rollierend mit 2 Jahren Historie und testet monatlich.",
    )
    add_common_data_args(walk_parser)
    walk_parser.add_argument(
        "--sequence-hours",
        "--sequence-bars",
        dest="sequence_hours",
        type=int,
        default=DEFAULT_SEQUENCE_BARS,
        help=f"Input-Laenge in OHLCV-Bars. Default: {DEFAULT_SEQUENCE_BARS} fuer 7 Tage 4h-Daten.",
    )
    walk_parser.add_argument(
        "--event-threshold",
        type=float,
        default=DEFAULT_EVENT_THRESHOLD,
        help=f"Positive Verlust-/Gewinnschwelle, z.B. 0.03 fuer 3%%. Default: {DEFAULT_EVENT_THRESHOLD}.",
    )
    walk_parser.add_argument("--event-direction", choices=["down", "up"], default="down")
    walk_parser.add_argument(
        "--min-hours-per-day",
        type=int,
        default=DEFAULT_MIN_INTRADAY_BARS_PER_DAY,
        help=(
            "Reserviert fuer CSV-/Datenqualitaetschecks. "
            f"Default: {DEFAULT_MIN_INTRADAY_BARS_PER_DAY} fuer 4h-Daten."
        ),
    )
    walk_parser.add_argument(
        "--prediction-days",
        type=float,
        default=DEFAULT_PREDICTION_DAYS,
        help=(
            "Prognosehorizont in Tagen. Bei 4h-Daten entsprechen 1d=6 Bars. "
            f"Default: {DEFAULT_PREDICTION_DAYS:g}."
        ),
    )
    walk_parser.add_argument(
        "--horizon-bars",
        type=int,
        default=None,
        help="Explizite Anzahl Zukunfts-Bars. Ueberschreibt --prediction-days.",
    )
    walk_parser.add_argument(
        "--return-mode",
        choices=["cumulative", "step"],
        default=DEFAULT_RETURN_MODE,
        help=(
            "cumulative misst Future-Close gegen Cutoff-Close; "
            "step misst einzelne Bar-to-Bar-Returns. Default: cumulative."
        ),
    )
    walk_parser.add_argument(
        "--sample-stride-bars",
        type=int,
        default=DEFAULT_SAMPLE_STRIDE_BARS,
        help=f"Abstand der Cutoff-Bars im Trainingsset. Default: {DEFAULT_SAMPLE_STRIDE_BARS}.",
    )
    walk_parser.add_argument("--train-years", type=int, default=DEFAULT_WALK_FORWARD_TRAIN_YEARS)
    walk_parser.add_argument("--test-months", type=int, default=DEFAULT_WALK_FORWARD_TEST_MONTHS)
    walk_parser.add_argument("--step-months", type=int, default=DEFAULT_WALK_FORWARD_STEP_MONTHS)
    walk_parser.add_argument("--max-folds", type=int, default=None)
    walk_parser.add_argument("--min-train-samples", type=int, default=500)
    walk_parser.add_argument("--min-val-samples", type=int, default=100)
    walk_parser.add_argument("--min-test-samples", type=int, default=50)
    walk_parser.add_argument("--train-frac", type=float, default=0.70)
    walk_parser.add_argument("--val-frac", type=float, default=0.15)
    walk_parser.add_argument("--hidden-dim", type=int, default=64)
    walk_parser.add_argument("--num-layers", type=int, default=2)
    walk_parser.add_argument("--dropout", type=float, default=0.20)
    walk_parser.add_argument("--batch-size", type=int, default=128)
    walk_parser.add_argument("--epochs", type=int, default=10)
    walk_parser.add_argument("--patience", type=int, default=4)
    walk_parser.add_argument("--learning-rate", type=float, default=1e-3)
    walk_parser.add_argument("--weight-decay", type=float, default=1e-4)
    walk_parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    walk_parser.add_argument("--decision-threshold", type=float, default=0.50)
    walk_parser.add_argument(
        "--threshold-mode",
        choices=["fixed", "best-f1", "best-f2", "target-recall", "top-rate"],
        default=DEFAULT_THRESHOLD_MODE,
        help="Wählt den Klassifikations-Threshold nur auf dem Validation-Fenster. Default: best-f2.",
    )
    walk_parser.add_argument(
        "--threshold-grid",
        type=str,
        default=None,
        help="Kommagetrennte Threshold-Werte. Default: 0.01 bis 0.99.",
    )
    walk_parser.add_argument("--target-recall", type=float, default=DEFAULT_TARGET_RECALL)
    walk_parser.add_argument("--top-rate", type=float, default=DEFAULT_TOP_RATE)
    walk_parser.add_argument(
        "--max-alert-rate",
        type=float,
        default=DEFAULT_MAX_ALERT_RATE,
        help="Maximaler Validation-Anteil positiver Signale bei automatischer Threshold-Wahl. Default: 0.30.",
    )
    walk_parser.add_argument(
        "--loss-type",
        choices=["weighted-bce", "focal"],
        default=DEFAULT_LOSS_TYPE,
        help="Loss-Funktion für seltene Events. Default: focal.",
    )
    walk_parser.add_argument("--focal-gamma", type=float, default=DEFAULT_FOCAL_GAMMA)
    walk_parser.add_argument("--seed", type=int, default=42)
    walk_parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
    )
    walk_parser.add_argument(
        "--verbose-epochs",
        action="store_true",
        help="Gibt train_loss/val_loss pro Epoch aus. Default: aus.",
    )
    walk_parser.add_argument("--out-dir", type=str, default=DEFAULT_WALK_FORWARD_OUTPUT_DIR)

    hpo_parser = subparsers.add_parser(
        "hpo",
        help="Optuna-HPO auf dem ganzen Zeitraum mit pooled F1 als Objective.",
    )
    add_common_data_args(hpo_parser)
    hpo_parser.add_argument(
        "--event-threshold",
        type=float,
        default=DEFAULT_EVENT_THRESHOLD,
        help=f"Positive Verlust-/Gewinnschwelle, z.B. 0.03 fuer 3%%. Default: {DEFAULT_EVENT_THRESHOLD}.",
    )
    hpo_parser.add_argument("--event-direction", choices=["down", "up"], default="down")
    hpo_parser.add_argument(
        "--min-hours-per-day",
        type=int,
        default=DEFAULT_MIN_INTRADAY_BARS_PER_DAY,
        help=(
            "Reserviert fuer CSV-/Datenqualitaetschecks. "
            f"Default: {DEFAULT_MIN_INTRADAY_BARS_PER_DAY} fuer 4h-Daten."
        ),
    )
    hpo_parser.add_argument(
        "--prediction-days",
        type=float,
        default=DEFAULT_PREDICTION_DAYS,
        help=(
            "Prognosehorizont in Tagen. Bei 4h-Daten entsprechen 1d=6 Bars. "
            f"Default: {DEFAULT_PREDICTION_DAYS:g}."
        ),
    )
    hpo_parser.add_argument(
        "--horizon-bars",
        type=int,
        default=None,
        help="Explizite Anzahl Zukunfts-Bars. Ueberschreibt --prediction-days.",
    )
    hpo_parser.add_argument(
        "--return-mode",
        choices=["cumulative", "step"],
        default=DEFAULT_RETURN_MODE,
        help=(
            "cumulative misst Future-Close gegen Cutoff-Close; "
            "step misst einzelne Bar-to-Bar-Returns. Default: cumulative."
        ),
    )
    hpo_parser.add_argument(
        "--sample-stride-bars",
        type=int,
        default=DEFAULT_SAMPLE_STRIDE_BARS,
        help=f"Abstand der Cutoff-Bars im Trainingsset. Default: {DEFAULT_SAMPLE_STRIDE_BARS}.",
    )
    hpo_parser.add_argument("--train-years", type=int, default=DEFAULT_WALK_FORWARD_TRAIN_YEARS)
    hpo_parser.add_argument("--test-months", type=int, default=DEFAULT_WALK_FORWARD_TEST_MONTHS)
    hpo_parser.add_argument("--step-months", type=int, default=DEFAULT_WALK_FORWARD_STEP_MONTHS)
    hpo_parser.add_argument("--hpo-max-folds", type=int, default=None)
    hpo_parser.add_argument("--min-train-samples", type=int, default=500)
    hpo_parser.add_argument("--min-val-samples", type=int, default=100)
    hpo_parser.add_argument("--min-test-samples", type=int, default=50)
    hpo_parser.add_argument("--train-frac", type=float, default=0.70)
    hpo_parser.add_argument("--val-frac", type=float, default=0.15)
    hpo_parser.add_argument("--epochs", type=int, default=6)
    hpo_parser.add_argument("--patience", type=int, default=3)
    hpo_parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    hpo_parser.add_argument(
        "--threshold-grid",
        type=str,
        default=None,
        help="Kommagetrennte Threshold-Werte. Default: 0.01 bis 0.99.",
    )
    hpo_parser.add_argument("--seed", type=int, default=42)
    hpo_parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
    )
    hpo_parser.add_argument(
        "--verbose-epochs",
        action="store_true",
        help="Gibt train_loss/val_loss pro Epoch aus. Default: aus.",
    )
    hpo_parser.add_argument(
        "--verbose-hpo",
        action="store_true",
        help="Reserviert fuer Kompatibilitaet; HPO loggt immer nur pro Trial, nicht pro Fold.",
    )
    hpo_parser.add_argument(
        "--hpo-trials",
        type=int,
        default=DEFAULT_HPO_TRIALS,
        help=f"Anzahl Optuna-Trials. Default: {DEFAULT_HPO_TRIALS}.",
    )
    hpo_parser.add_argument("--hpo-seed", type=int, default=DEFAULT_HPO_SEED)
    hpo_parser.add_argument(
        "--hpo-sequence-bars",
        type=str,
        default="30,42,84",
        help="Kommagetrennte Sequenzlaengen in 4h-Bars fuer HPO. Default: 30,42,84.",
    )
    hpo_parser.add_argument("--hpo-hidden-dims", type=str, default="32,64,96")
    hpo_parser.add_argument("--hpo-num-layers", type=str, default="1,2")
    hpo_parser.add_argument("--hpo-dropouts", type=str, default="0.1,0.2,0.3")
    hpo_parser.add_argument("--hpo-batch-sizes", type=str, default="512,1024")
    hpo_parser.add_argument("--hpo-learning-rates", type=str, default="0.0003,0.001,0.003")
    hpo_parser.add_argument("--hpo-weight-decays", type=str, default="0,0.0001,0.001")
    hpo_parser.add_argument(
        "--hpo-threshold-modes",
        type=str,
        default="best-f1,best-f2,target-recall",
        help="Kommagetrennte Threshold-Modi fuer HPO.",
    )
    hpo_parser.add_argument("--hpo-decision-thresholds", type=str, default="0.5")
    hpo_parser.add_argument("--hpo-target-recalls", type=str, default="0.3,0.5,0.7")
    hpo_parser.add_argument("--hpo-top-rates", type=str, default="0.05,0.1,0.2")
    hpo_parser.add_argument("--hpo-max-alert-rates", type=str, default="0.2,0.3,0.4")
    hpo_parser.add_argument("--hpo-loss-types", type=str, default="weighted-bce,focal")
    hpo_parser.add_argument("--hpo-focal-gammas", type=str, default="1.0,2.0")
    hpo_parser.add_argument("--out-dir", type=str, default=DEFAULT_HPO_OUTPUT_DIR)

    predict_parser = subparsers.add_parser(
        "predict",
        help="Schätzt die Event-Wahrscheinlichkeit mit einem Checkpoint.",
    )
    predict_parser.add_argument(
        "--data",
        type=str,
        default=DEFAULT_DB,
        help=f"Lokale SQLite-DB oder CSV mit aktuellen OHLCV-Daten. Default: {DEFAULT_DB}.",
    )
    predict_parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Pfad zu gap_event_lstm.pt.",
    )
    predict_parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
    )

    return parser


class GapEventLSTMTests(unittest.TestCase):
    def _synthetic_ohlcv(self, days: int = 80) -> pd.DataFrame:
        rng = np.random.default_rng(7)

        periods = days * 24
        timestamp = pd.date_range("2024-01-01", periods=periods, freq="h", tz="UTC")

        returns = rng.normal(0.0002, 0.01, size=periods)

        event_days = [day for day in [20, 35, 50, 65] if day < days]

        for day in event_days:
            returns[day * 24 + 12] -= 0.18

        close = 100.0 * np.exp(np.cumsum(returns))
        open_ = np.r_[close[0], close[:-1]]
        high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.01, size=periods))
        low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.01, size=periods))
        volume = rng.lognormal(mean=6.0, sigma=0.5, size=periods)

        return pd.DataFrame(
            {
                "timestamp": timestamp.astype(str),
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            }
        )

    def test_label_direction_down(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ohlcv.csv"

            self._synthetic_ohlcv(days=40).to_csv(path, index=False)

            config = DataConfig(
                timestamp_col="timestamp",
                open_col="open",
                high_col="high",
                low_col="low",
                close_col="close",
                volume_col="volume",
                input_timezone="UTC",
                market_timezone="UTC",
                sequence_hours=48,
                event_threshold=0.10,
                event_direction="down",
                min_hours_per_day=20,
                data_source="csv",
                interval="1h",
            )

            prepared = prepare_dataset(str(path), config)

            self.assertEqual(prepared["X"].ndim, 3)
            self.assertGreater(prepared["y"].sum(), 0)

    def test_forward_bar_label_uses_first_future_trigger(self) -> None:
        dates = pd.date_range("2024-01-01", periods=14, freq="4h", tz="UTC")
        closes = np.asarray(
            [100, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101],
            dtype=float,
        )
        df = pd.DataFrame({"close": closes}, index=dates)

        labels = build_forward_bar_gap_event_labels(
            df=df,
            event_threshold=0.10,
            event_direction="down",
            prediction_horizon_bars=6,
            sample_stride_bars=6,
            return_mode="cumulative",
        )

        self.assertEqual(labels["event"].tolist(), [1, 0])
        self.assertAlmostEqual(float(labels["event_return"].iloc[0]), -0.11)
        self.assertEqual(labels["event_timestamp"].iloc[0], dates[1])
        self.assertEqual(labels["feature_cutoff"].iloc[0], dates[0])
        self.assertEqual(int(labels["prediction_horizon_bars"].iloc[0]), 6)

    def test_sqlite_loader_reads_ohlcv_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ohlcv.sqlite"
            timestamps = pd.date_range("2024-01-01", periods=12, freq="4h", tz="UTC")
            rows = []

            for i, ts in enumerate(timestamps):
                close = 100.0 + float(i)
                rows.append(
                    (
                        "BTCUSDT",
                        "4h",
                        int(ts.timestamp() * 1000),
                        close,
                        close + 1.0,
                        close - 1.0,
                        close,
                        10.0,
                    )
                )

            conn = sqlite3.connect(db_path)
            try:
                conn.execute(
                    """
                    CREATE TABLE ohlcv (
                        symbol TEXT NOT NULL,
                        interval TEXT NOT NULL,
                        open_time INTEGER NOT NULL,
                        open REAL NOT NULL,
                        high REAL NOT NULL,
                        low REAL NOT NULL,
                        close REAL NOT NULL,
                        volume REAL
                    )
                    """
                )
                conn.executemany(
                    """
                    INSERT INTO ohlcv
                    (symbol, interval, open_time, open, high, low, close, volume)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                conn.commit()
            finally:
                conn.close()

            config = DataConfig(
                timestamp_col="timestamp",
                open_col="open",
                high_col="high",
                low_col="low",
                close_col="close",
                volume_col="volume",
                input_timezone="UTC",
                market_timezone="UTC",
                sequence_hours=6,
                event_threshold=0.08,
                event_direction="down",
                min_hours_per_day=6,
                data_source="sqlite",
                symbol="BTCUSDT",
                interval="4h",
            )

            loaded = load_ohlcv_history(str(db_path), config)

            self.assertEqual(len(loaded), 12)
            self.assertIsNotNone(loaded.index.tz)
            self.assertEqual(float(loaded["close"].iloc[-1]), 111.0)

    def test_standardizer_shape(self) -> None:
        X = np.random.default_rng(1).normal(size=(20, 10, 5)).astype(np.float32)

        scaler = fit_standardizer(X[:10])
        Xt = transform_with_standardizer(X, scaler)

        self.assertEqual(Xt.shape, X.shape)

    def test_model_forward_shape(self) -> None:
        model = GapEventLSTM(
            ModelConfig(
                input_dim=5,
                hidden_dim=8,
                num_layers=1,
                dropout=0.1,
            )
        )

        x = torch.randn(4, 10, 5)
        logits = model(x)

        self.assertEqual(tuple(logits.shape), (4,))


def run_tests() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GapEventLSTMTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)

    return 0 if result.wasSuccessful() else 1


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    raw_args = list(sys.argv[1:] if argv is None else argv)

    if not raw_args:
        print(
            "Keine CLI-Argumente erkannt; starte Optuna-HPO mit den Repo-Defaults "
            "(50 Trials, BTCUSDT 4h, -3%, 1d, pooled F1).",
            flush=True,
        )
        raw_args = ["hpo"]

    args = parser.parse_args(raw_args)

    if args.run_tests:
        raise SystemExit(run_tests())

    if args.command is None:
        parser.error("Bitte Subcommand 'walk-forward', 'hpo', 'train' oder 'predict' angeben.")

    try:
        if args.command == "train":
            train_command(args)
        elif args.command == "walk-forward":
            walk_forward_command(args)
        elif args.command == "hpo":
            hpo_command(args)
        elif args.command == "predict":
            predict_command(args)
        else:
            parser.error(f"Unbekanntes Command: {args.command}")

    except Exception as exc:
        print(f"Fehler: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()


# Beispiel Training:
#
# Startbutton / ohne Argumente:
#
# python gap_event_lstm.py
#
# Explizit identisch: Optuna-HPO mit 50 Trials auf dem ganzen verfuegbaren Zeitraum.
#
# python gap_event_lstm.py hpo
#
# Walk-Forward-Auswertung: 2 Jahre Training, 1 Monat Test, monatlich weiterrollen.
#
# python gap_event_lstm.py walk-forward
#
# Einfacher Holdout-Trainingslauf:
#
# python gap_event_lstm.py train \
#   --event-direction down \
#   --event-threshold 0.03 \
#   --sequence-bars 42 \
#   --prediction-days 1 \
#   --return-mode cumulative \
#   --sample-stride-bars 1 \
#   --min-hours-per-day 6 \
#   --market-timezone UTC \
#   --epochs 50 \
#   --out-dir outputs/gap_lstm_artifacts
#
# Beispiel Inferenz mit dem gespeicherten Checkpoint:
#
# python gap_event_lstm.py predict \
#   --checkpoint outputs/gap_lstm_artifacts/gap_event_lstm.pt
#
# Unit-Tests:
#
# python gap_event_lstm.py --run-tests
