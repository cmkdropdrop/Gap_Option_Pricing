#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Anforderung: :contentReference[oaicite:0]{index=0}

"""
gap_option_pricer.py

Gap-Option-Pricing-Tool auf Basis ausschließlich historischer lokaler Daten.

Implementierte Methoden:
1. Analytische Reiner-Rubinstein-/Black-Scholes-Gap-Formel mit historisch geschätzter Volatilität.
2. Cox-Ross-Rubinstein-Binomialbaum mit derselben historisch geschätzten Volatilität.
3. Empirischer historischer Ansatz auf Basis realisierter historischer Gap-Payoffs.

Keine externen Daten-Downloads.
Keine Optionsmarktdaten.
Keine implizite Volatilität.
Keine Optionspreis-Kalibrierung.
Kein historischer Aktien-Drift im Pricing.
"""

from __future__ import annotations

import argparse
import csv
import math
import sqlite3
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union

import numpy as np
import pandas as pd


OptionType = Literal["call", "put"]

DEFAULT_GAP_THRESHOLD_MODE = "fixed"
DEFAULT_GAP_THRESHOLD = -0.10
DEFAULT_GAP_WINDOW_DAYS = 2
DEFAULT_MATURITY_DAYS = 7
DEFAULT_DB = "BTCUSDT_4h_ohlcv.sqlite"
DEFAULT_SYMBOL = "BTCUSDT"
DEFAULT_INTERVAL = "4h"
DEFAULT_MIN_INTRADAY_BARS_PER_DAY = 6


def load_price_history(path: str) -> pd.DataFrame:
    """
    Lädt eine Preis-CSV mit Pflichtspalten date und close.

    Erwartete CSV-Struktur:
        date,close
        2023-01-02,101.25
        2023-01-03,102.10
    """
    if not path:
        raise ValueError("Pfad zur Preis-CSV fehlt.")

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Preis-CSV existiert nicht: {path}")

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        raise ValueError(f"Preis-CSV konnte nicht gelesen werden: {path}") from exc

    required_columns = {"date", "close"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(
            f"Preis-CSV muss die Spalten {sorted(required_columns)} enthalten. "
            f"Fehlende Spalten: {sorted(missing)}"
        )

    df = df.loc[:, ["date", "close"]].copy()

    try:
        df["date"] = pd.to_datetime(df["date"], errors="raise")
    except Exception as exc:
        raise ValueError("Spalte 'date' in der Preis-CSV konnte nicht als Datum geparst werden.") from exc

    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["date", "close"])
    df = df.sort_values("date", ascending=True).reset_index(drop=True)

    if df.empty:
        raise ValueError("Preis-CSV enthält nach Bereinigung keine gültigen Beobachtungen.")

    if (df["close"] <= 0).any():
        raise ValueError("Alle Schlusskurse in der Spalte 'close' müssen strikt positiv sein.")

    return df


def load_daily_closes_from_sqlite(
    db_path: str,
    symbol: str,
    interval: str,
    min_hours_per_day: int = 20,
) -> pd.DataFrame:
    """
    Load hourly OHLCV data from the local SQLite database and aggregate it to
    UTC daily closing prices.

    The returned frame has the same basic shape as the CSV price loader:
    date, close. Partial days with fewer than min_hours_per_day observations are
    excluded by default.
    """
    if not db_path:
        raise ValueError("Pfad zur SQLite-Datenbank fehlt.")

    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"SQLite-Datenbank existiert nicht: {db_path}")

    if not symbol:
        raise ValueError("symbol darf nicht leer sein.")

    if not interval:
        raise ValueError("interval darf nicht leer sein.")

    if min_hours_per_day <= 0:
        raise ValueError("min_hours_per_day muss strikt positiv sein.")

    query = """
        SELECT open_time, close
        FROM ohlcv
        WHERE symbol = ? AND interval = ?
        ORDER BY open_time ASC
    """

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(path)
        hourly = pd.read_sql_query(query, conn, params=(symbol, interval))
    except Exception as exc:
        raise ValueError(f"SQLite-Datenbank konnte nicht gelesen werden: {db_path}") from exc
    finally:
        if conn is not None:
            conn.close()

    if hourly.empty:
        raise ValueError(
            f"Keine OHLCV-Daten fuer symbol={symbol!r} und interval={interval!r} gefunden."
        )

    hourly["open_time"] = pd.to_numeric(hourly["open_time"], errors="coerce")
    hourly["close"] = pd.to_numeric(hourly["close"], errors="coerce")
    hourly = hourly.dropna(subset=["open_time", "close"])
    hourly = hourly.sort_values("open_time", ascending=True).reset_index(drop=True)

    if hourly.empty:
        raise ValueError("SQLite-OHLCV-Daten enthalten nach Bereinigung keine gueltigen Zeilen.")

    if (hourly["close"] <= 0).any():
        raise ValueError("Alle Schlusskurse in der SQLite-Datenbank muessen strikt positiv sein.")

    hourly["timestamp"] = pd.to_datetime(hourly["open_time"], unit="ms", utc=True)
    hourly["date"] = hourly["timestamp"].dt.floor("D")

    daily = (
        hourly.groupby("date", as_index=False)
        .agg(close=("close", "last"), observations=("close", "size"))
        .sort_values("date", ascending=True)
        .reset_index(drop=True)
    )
    daily = daily[daily["observations"] >= int(min_hours_per_day)].copy()
    daily = daily.loc[:, ["date", "close", "observations"]].reset_index(drop=True)

    if daily.empty:
        raise ValueError(
            "Nach Filterung partieller Tage sind keine Tages-Schlusskurse uebrig. "
            "Bitte --min-hours-per-day reduzieren."
        )

    return daily


def load_rate_series(path: str, value_col: str) -> pd.DataFrame:
    """
    Lädt eine Zeitreihe mit Pflichtspalten date und value_col.

    Für Zinsen:
        value_col='rate'

    Für Dividendenrenditen:
        value_col='dividend_yield'
    """
    if not path:
        raise ValueError(f"Pfad zur CSV für '{value_col}' fehlt.")

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV existiert nicht: {path}")

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        raise ValueError(f"CSV konnte nicht gelesen werden: {path}") from exc

    required_columns = {"date", value_col}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(
            f"CSV muss die Spalten {sorted(required_columns)} enthalten. "
            f"Fehlende Spalten: {sorted(missing)}"
        )

    df = df.loc[:, ["date", value_col]].copy()

    try:
        df["date"] = pd.to_datetime(df["date"], errors="raise")
    except Exception as exc:
        raise ValueError(f"Spalte 'date' in der CSV für '{value_col}' konnte nicht als Datum geparst werden.") from exc

    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=["date", value_col])
    df = df.sort_values("date", ascending=True).reset_index(drop=True)

    if df.empty:
        raise ValueError(f"CSV für '{value_col}' enthält nach Bereinigung keine gültigen Beobachtungen.")

    return df


def estimate_historical_volatility(
    prices: pd.DataFrame,
    lookback_days: int,
    annualization: int,
) -> float:
    """
    Schätzt historische Volatilität aus den letzten lookback_days + 1 Schlusskursen.

    Tägliche Log-Returns:
        log_return_t = ln(close_t / close_{t-1})

    Stichprobenstandardabweichung:
        ddof=1

    Annualisierung:
        sigma = std_daily * sqrt(annualization)
    """
    if lookback_days <= 0:
        raise ValueError("lookback_days muss strikt positiv sein.")

    if annualization <= 0:
        raise ValueError("annualization muss strikt positiv sein.")

    if "close" not in prices.columns:
        raise ValueError("Preisdaten müssen eine Spalte 'close' enthalten.")

    if len(prices) < lookback_days + 1:
        raise ValueError(
            f"Für lookback_days={lookback_days} werden mindestens {lookback_days + 1} "
            f"Preisbeobachtungen benötigt. Vorhanden: {len(prices)}"
        )

    window = prices.tail(lookback_days + 1).copy()

    if (window["close"] <= 0).any():
        raise ValueError("Alle Schlusskurse im Volatilitätsfenster müssen strikt positiv sein.")

    log_returns = np.log(window["close"].to_numpy(dtype=float)[1:] / window["close"].to_numpy(dtype=float)[:-1])

    if len(log_returns) < 2:
        raise ValueError("Für die Stichprobenstandardabweichung werden mindestens zwei Returns benötigt.")

    std_daily = float(np.std(log_returns, ddof=1))
    sigma = std_daily * math.sqrt(float(annualization))

    if not math.isfinite(sigma):
        raise ValueError("Historische Volatilität konnte nicht als endlicher Wert berechnet werden.")

    return float(sigma)


def select_historical_scalar(
    df: pd.DataFrame,
    value_col: str,
    mode: str,
    lookback_days: int,
) -> float:
    """
    Wählt einen skalaren historischen Wert aus einer Zeitreihe.

    mode='latest':
        letzter verfügbarer Wert

    mode='average':
        Durchschnitt der letzten lookback_days verfügbaren Werte
    """
    if value_col not in df.columns:
        raise ValueError(f"Zeitreihe enthält die Spalte '{value_col}' nicht.")

    if mode not in {"latest", "average"}:
        raise ValueError("mode muss entweder 'latest' oder 'average' sein.")

    clean = df.dropna(subset=[value_col]).sort_values("date", ascending=True).reset_index(drop=True)

    if clean.empty:
        raise ValueError(f"Zeitreihe für '{value_col}' enthält keine gültigen Werte.")

    if mode == "latest":
        selected = float(clean[value_col].iloc[-1])
    else:
        if lookback_days <= 0:
            raise ValueError("lookback_days muss strikt positiv sein.")
        selected = float(clean[value_col].tail(lookback_days).mean())

    if not math.isfinite(selected):
        raise ValueError(f"Ausgewählter Wert für '{value_col}' ist nicht endlich.")

    return selected


def norm_cdf(x: float) -> float:
    """
    Standardnormalverteilungsfunktion Phi(x).

    Nutzt scipy.stats.norm.cdf, falls scipy installiert ist.
    Andernfalls Fallback über math.erf:
        Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))
    """
    try:
        from scipy.stats import norm  # type: ignore

        return float(norm.cdf(x))
    except Exception:
        return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def gap_payoff(
    ST: Union[float, np.ndarray],
    k_payoff: float,
    k_trigger: float,
    option_type: str,
) -> Union[float, np.ndarray]:
    """
    Exakter Gap-Payoff.

    Gap Call:
        payoff_call = (S_T - K_payoff) * 1{S_T > K_trigger}

    Gap Put:
        payoff_put = (K_payoff - S_T) * 1{S_T < K_trigger}

    Wichtig:
    Es wird bewusst kein max(S_T - K_payoff, 0) verwendet, da ein Gap-Payoff
    je nach Verhältnis von K_payoff und K_trigger theoretisch negativ sein kann.
    """
    if k_payoff <= 0:
        raise ValueError("k_payoff muss strikt positiv sein.")

    if k_trigger <= 0:
        raise ValueError("k_trigger muss strikt positiv sein.")

    if option_type not in {"call", "put"}:
        raise ValueError("option_type muss entweder 'call' oder 'put' sein.")

    if isinstance(ST, np.ndarray):
        st_array = ST.astype(float, copy=False)
        if option_type == "call":
            return np.where(st_array > k_trigger, st_array - k_payoff, 0.0)
        return np.where(st_array < k_trigger, k_payoff - st_array, 0.0)

    st_float = float(ST)
    if option_type == "call":
        return st_float - k_payoff if st_float > k_trigger else 0.0

    return k_payoff - st_float if st_float < k_trigger else 0.0


def _validate_common_pricing_inputs(
    S0: float,
    k_payoff: float,
    k_trigger: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
) -> None:
    if S0 <= 0:
        raise ValueError("S0 muss strikt positiv sein.")

    if k_payoff <= 0:
        raise ValueError("k_payoff muss strikt positiv sein.")

    if k_trigger <= 0:
        raise ValueError("k_trigger muss strikt positiv sein.")

    if T < 0:
        raise ValueError("T darf nicht negativ sein.")

    if sigma < 0:
        raise ValueError("sigma darf nicht negativ sein.")

    for name, value in {
        "S0": S0,
        "k_payoff": k_payoff,
        "k_trigger": k_trigger,
        "T": T,
        "r": r,
        "q": q,
        "sigma": sigma,
    }.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} muss endlich sein.")

    if option_type not in {"call", "put"}:
        raise ValueError("option_type muss entweder 'call' oder 'put' sein.")


def _deterministic_discounted_gap_payoff(
    S0: float,
    k_payoff: float,
    k_trigger: float,
    T: float,
    r: float,
    q: float,
    option_type: str,
) -> float:
    ST_det = S0 * math.exp((r - q) * T)
    payoff = float(gap_payoff(ST_det, k_payoff, k_trigger, option_type))
    return math.exp(-r * T) * payoff


def price_gap_analytic(
    S0: float,
    k_payoff: float,
    k_trigger: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
) -> float:
    """
    Analytische Reiner-Rubinstein-/Black-Scholes-Gap-Formel.

    Für T > 0 und sigma > 0:
        d1 = (ln(S0 / K_trigger) + (r - q + 0.5 * sigma^2) * T) / (sigma * sqrt(T))
        d2 = d1 - sigma * sqrt(T)

    Gap Call:
        price = S0 * exp(-q*T) * Phi(d1) - K_payoff * exp(-r*T) * Phi(d2)

    Gap Put:
        price = K_payoff * exp(-r*T) * Phi(-d2) - S0 * exp(-q*T) * Phi(-d1)
    """
    _validate_common_pricing_inputs(S0, k_payoff, k_trigger, T, r, q, sigma, option_type)

    if T == 0:
        return float(gap_payoff(S0, k_payoff, k_trigger, option_type))

    if sigma == 0:
        return _deterministic_discounted_gap_payoff(S0, k_payoff, k_trigger, T, r, q, option_type)

    sqrt_T = math.sqrt(T)
    d1 = (
        math.log(S0 / k_trigger)
        + (r - q + 0.5 * sigma * sigma) * T
    ) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    if option_type == "call":
        price = (
            S0 * math.exp(-q * T) * norm_cdf(d1)
            - k_payoff * math.exp(-r * T) * norm_cdf(d2)
        )
    else:
        price = (
            k_payoff * math.exp(-r * T) * norm_cdf(-d2)
            - S0 * math.exp(-q * T) * norm_cdf(-d1)
        )

    if not math.isfinite(price):
        raise ValueError("Analytischer Gap-Preis ist nicht endlich.")

    return float(price)


def _crr_probability_is_valid(
    r: float,
    q: float,
    sigma: float,
    dt: float,
) -> bool:
    if dt <= 0 or sigma <= 0:
        return True

    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    denominator = u - d

    if denominator == 0:
        return False

    p = (math.exp((r - q) * dt) - d) / denominator
    return 0.0 <= p <= 1.0 and math.isfinite(p)


def _find_valid_crr_steps(
    initial_steps: int,
    T: float,
    r: float,
    q: float,
    sigma: float,
    max_steps: int = 1_000_000,
) -> int:
    """
    Erhöht steps adaptiv, bis die CRR-Wahrscheinlichkeit p gültig ist.

    Für hinreichend kleine dt ist die Bedingung typischerweise erfüllbar.
    Falls nicht, wird eine klare Fehlermeldung ausgelöst.
    """
    if initial_steps <= 0:
        raise ValueError("steps muss strikt positiv sein.")

    steps = int(initial_steps)

    while steps <= max_steps:
        dt = T / float(steps)
        if _crr_probability_is_valid(r, q, sigma, dt):
            return steps

        if steps == max_steps:
            break

        steps = min(max_steps, max(steps + 1, steps * 2))

    raise ValueError(
        "CRR-Risikoneutralwahrscheinlichkeit p liegt auch nach adaptiver Erhöhung "
        f"bis steps={max_steps} nicht zwischen 0 und 1. "
        "Bitte prüfen Sie r, q, sigma, T und steps."
    )


def price_gap_crr(
    S0: float,
    k_payoff: float,
    k_trigger: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
    steps: int,
) -> float:
    """
    Vektorisierter Cox-Ross-Rubinstein-Binomialbaum für Gap-Optionen.

    dt = T / steps
    u = exp(sigma * sqrt(dt))
    d = 1 / u
    p = (exp((r - q) * dt) - d) / (u - d)

    Terminalpreise werden numerisch stabil über Logarithmen berechnet:
        log_ST = log(S0) + j*log(u) + (steps-j)*log(d)
        S_T = exp(log_ST)
    """
    _validate_common_pricing_inputs(S0, k_payoff, k_trigger, T, r, q, sigma, option_type)

    if steps <= 0:
        raise ValueError("steps muss strikt positiv sein.")

    if T == 0:
        return float(gap_payoff(S0, k_payoff, k_trigger, option_type))

    if sigma == 0:
        return _deterministic_discounted_gap_payoff(S0, k_payoff, k_trigger, T, r, q, option_type)

    effective_steps = _find_valid_crr_steps(
        initial_steps=steps,
        T=T,
        r=r,
        q=q,
        sigma=sigma,
        max_steps=1_000_000,
    )

    dt = T / float(effective_steps)
    sqrt_dt = math.sqrt(dt)
    u = math.exp(sigma * sqrt_dt)
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)

    if not (0.0 <= p <= 1.0):
        raise ValueError(
            f"Ungültige CRR-Risikoneutralwahrscheinlichkeit p={p}. "
            "p muss zwischen 0 und 1 liegen."
        )

    discount = math.exp(-r * dt)

    j = np.arange(effective_steps + 1, dtype=np.float64)
    log_u = math.log(u)
    log_d = math.log(d)
    log_ST = math.log(S0) + j * log_u + (float(effective_steps) - j) * log_d

    try:
        ST = np.exp(log_ST)
    except FloatingPointError as exc:
        raise ValueError("Terminalpreise im CRR-Baum konnten numerisch nicht stabil berechnet werden.") from exc

    values = np.asarray(gap_payoff(ST, k_payoff, k_trigger, option_type), dtype=np.float64)

    if not np.all(np.isfinite(values)):
        raise ValueError("Terminal-Payoffs im CRR-Baum enthalten nicht-endliche Werte.")

    for _ in range(effective_steps - 1, -1, -1):
        values = discount * (p * values[1:] + (1.0 - p) * values[:-1])

    result = float(values[0])

    if not math.isfinite(result):
        raise ValueError("CRR-Gap-Preis ist nicht endlich.")

    return result


def _validate_cli_numeric_inputs(args: argparse.Namespace) -> None:
    if args.k_payoff is not None and args.k_payoff <= 0:
        raise ValueError("--k-payoff muss strikt positiv sein.")

    if args.k_trigger is not None and args.k_trigger <= 0:
        raise ValueError("--k-trigger muss strikt positiv sein.")

    if args.maturity_days is not None and args.maturity_days <= 0:
        raise ValueError("--maturity-days muss strikt positiv sein.")

    maturity_days = _resolve_backtest_maturity_days(args)
    gap_window_days = _resolve_gap_window_days(args)
    gap_window_days = _resolve_gap_window_days(args)
    _validate_gap_window_days(gap_window_days, maturity_days)

    if args.steps <= 0:
        raise ValueError("--steps muss strikt positiv sein.")

    if args.lookback_days <= 0:
        raise ValueError("--lookback-days muss strikt positiv sein.")

    if args.annualization <= 0:
        raise ValueError("--annualization muss strikt positiv sein.")


def run_pricing(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Fuehrt das vollstaendige Pricing fuer die Fenster-Rendite-Gap-Option aus.
    """
    _validate_cli_numeric_inputs(args)
    maturity_days = _resolve_backtest_maturity_days(args)
    gap_window_days = _resolve_gap_window_days(args)
    annualization = int(args.annualization)

    if getattr(args, "option_type", None) not in {None, "put"}:
        raise ValueError(
            "Die Projekt-Gap-Option bezieht sich auf eine negative Fenster-Rendite "
            "und wird als Put-Payoff bewertet. Bitte --option-type put verwenden "
            "oder den Parameter weglassen."
        )

    if getattr(args, "prices", None):
        prices = load_price_history(args.prices)
        data_source = args.prices
    else:
        prices = load_daily_closes_from_sqlite(
            db_path=getattr(args, "db", DEFAULT_DB),
            symbol=getattr(args, "symbol", DEFAULT_SYMBOL),
            interval=getattr(args, "interval", DEFAULT_INTERVAL),
            min_hours_per_day=getattr(args, "min_hours_per_day", DEFAULT_MIN_INTRADAY_BARS_PER_DAY),
        )
        data_source = getattr(args, "db", DEFAULT_DB)

    if len(prices) < args.lookback_days + 1:
        raise ValueError(
            f"Für lookback_days={args.lookback_days} werden mindestens "
            f"{args.lookback_days + 1} Preisbeobachtungen benötigt. Vorhanden: {len(prices)}"
        )

    if len(prices) <= maturity_days:
        raise ValueError(
            "Nicht genug historische Tages-Schlusskurse fuer die empirische "
            f"Fenster-Rendite-Methode. Vorhanden: {len(prices)}, benoetigt: mehr als {maturity_days}."
        )

    gap_threshold = resolve_gap_threshold(args, prices.loc[:, ["date", "close"]].copy())
    S0 = float(prices["close"].iloc[-1])
    sigma = estimate_historical_volatility(
        prices=prices,
        lookback_days=args.lookback_days,
        annualization=annualization,
    )

    T = float(maturity_days) / float(annualization)

    if args.r is not None:
        r = float(args.r)
    elif args.rates:
        rate_df = load_rate_series(args.rates, "rate")
        r = select_historical_scalar(rate_df, "rate", args.rate_mode, args.lookback_days)
    else:
        raise ValueError(
            "Risikofreier Zinssatz fehlt. Bitte entweder --r setzen oder --rates mit einer CSV "
            "angeben, die die Spalten 'date' und 'rate' enthält."
        )

    if args.q is not None:
        q = float(args.q)
    elif args.dividends:
        dividend_df = load_rate_series(args.dividends, "dividend_yield")
        q = select_historical_scalar(dividend_df, "dividend_yield", args.rate_mode, args.lookback_days)
    else:
        q = 0.0
        warnings.warn(
            "Keine Dividendenrendite angegeben. Es wird q = 0.0 verwendet.",
            RuntimeWarning,
            stacklevel=2,
        )

    for name, value in {"r": r, "q": q}.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} muss endlich sein.")

    analytical_estimate = price_window_return_gap_put_analytic(
        S0=S0,
        gap_threshold=gap_threshold,
        maturity_days=maturity_days,
        gap_window_days=gap_window_days,
        r=r,
        q=q,
        sigma=sigma,
        annualization=annualization,
    )
    crr_estimate = price_window_return_gap_put_crr(
        S0=S0,
        gap_threshold=gap_threshold,
        maturity_days=maturity_days,
        gap_window_days=gap_window_days,
        r=r,
        q=q,
        sigma=sigma,
        annualization=annualization,
        steps=args.steps,
    )
    analytical_price = float(analytical_estimate["premium"])
    crr_price = float(crr_estimate["premium"])
    empirical_estimate = estimate_empirical_gap_premium_details(
        calibration_prices=prices.loc[:, ["date", "close"]].copy(),
        S0=S0,
        gap_threshold=gap_threshold,
        maturity_days=maturity_days,
        gap_window_days=gap_window_days,
        r=r,
        T=T,
        payoff_mode="window-event",
    )
    empirical_price = float(empirical_estimate["premium"])

    absolute_difference = abs(analytical_price - crr_price)
    if analytical_price != 0:
        relative_difference: Optional[float] = absolute_difference / abs(analytical_price)
    else:
        relative_difference = None

    return {
        "Historical data source": data_source,
        "Underlying last price S0": S0,
        "Option type": "put",
        "Payoff mode": "window-event",
        "Gap threshold": gap_threshold,
        "Gap window days": gap_window_days,
        "Window K_payoff": S0,
        "Window K_trigger": S0 * (1.0 + gap_threshold),
        "Maturity in days": maturity_days,
        "T in years": T,
        "Window T in years": float(analytical_estimate["window_T"]),
        "Lookback days": int(args.lookback_days),
        "Historical volatility sigma": sigma,
        "Risk-free rate r": r,
        "Dividend yield q": q,
        "Analytical gap price": analytical_price,
        "CRR gap price": crr_price,
        "Empirical gap price": empirical_price,
        "Analytical window gap price": float(analytical_estimate["window_premium"]),
        "CRR window gap price": float(crr_estimate["window_premium"]),
        "Analytical window event probability": float(
            analytical_estimate["window_event_probability"]
        ),
        "CRR window event probability": float(crr_estimate["window_event_probability"]),
        "Analytical discounted no-trigger price factor": float(
            analytical_estimate["discounted_no_trigger_price_factor"]
        ),
        "CRR discounted no-trigger price factor": float(
            crr_estimate["discounted_no_trigger_price_factor"]
        ),
        "Analytical first-trigger multiplier": float(
            analytical_estimate["first_trigger_multiplier"]
        ),
        "CRR first-trigger multiplier": float(crr_estimate["first_trigger_multiplier"]),
        "Empirical calibration windows": int(empirical_estimate["calibration_windows"]),
        "Empirical gap event probability": float(empirical_estimate["event_probability"]),
        "Empirical expected payoff ratio": float(empirical_estimate["mean_payoff_ratio"]),
        "Empirical average event payoff ratio": float(
            empirical_estimate["average_event_payoff_ratio"]
        ),
        "Absolute difference": absolute_difference,
        "Relative difference": relative_difference,
        "Analytical vs empirical absolute difference": abs(analytical_price - empirical_price),
    }


def _resolve_backtest_maturity_days(args: argparse.Namespace) -> int:
    return DEFAULT_MATURITY_DAYS if args.maturity_days is None else int(args.maturity_days)


def _resolve_gap_window_days(args: argparse.Namespace) -> int:
    return DEFAULT_GAP_WINDOW_DAYS if getattr(args, "gap_window_days", None) is None else int(args.gap_window_days)


def _validate_gap_window_days(gap_window_days: int, maturity_days: Optional[int] = None) -> None:
    if int(gap_window_days) <= 0:
        raise ValueError("--gap-window-days muss strikt positiv sein.")

    if maturity_days is not None and int(gap_window_days) > int(maturity_days):
        raise ValueError("--gap-window-days darf nicht groesser als --maturity-days sein.")


def _validate_gap_threshold(gap_threshold: float) -> None:
    if not math.isfinite(float(gap_threshold)):
        raise ValueError("--gap-threshold muss endlich sein.")

    if not -1.0 < float(gap_threshold) < 0.0:
        raise ValueError("--gap-threshold muss zwischen -1.0 und 0.0 liegen, z.B. -0.10.")


def _validate_gap_loss_quantile(gap_loss_quantile: float) -> None:
    if not math.isfinite(float(gap_loss_quantile)):
        raise ValueError("--gap-loss-quantile muss endlich sein.")

    if not 0.0 < float(gap_loss_quantile) < 1.0:
        raise ValueError("--gap-loss-quantile muss zwischen 0.0 und 1.0 liegen, z.B. 0.95.")


def _window_returns_from_closes(closes: np.ndarray, gap_window_days: int) -> np.ndarray:
    _validate_gap_window_days(gap_window_days)

    prices = np.asarray(closes, dtype=float)
    if len(prices) <= int(gap_window_days):
        raise ValueError(
            f"Fuer {gap_window_days}-Tagesrenditen werden mindestens "
            f"{gap_window_days + 1} Schlusskurse benoetigt."
        )

    if np.any(prices <= 0):
        raise ValueError("Alle Schlusskurse fuer Fenster-Renditen muessen strikt positiv sein.")

    window = int(gap_window_days)
    return prices[window:] / prices[:-window] - 1.0


def estimate_historical_gap_threshold(
    prices: pd.DataFrame,
    gap_loss_quantile: float,
    gap_window_days: int = DEFAULT_GAP_WINDOW_DAYS,
) -> float:
    """
    Estimates the down-gap trigger from historical window returns.

    A 95% loss quantile is equivalent to the 5% left-tail quantile of returns.
    The returned value is a negative return threshold, e.g. -0.035.
    """
    _validate_gap_loss_quantile(gap_loss_quantile)
    _validate_gap_window_days(gap_window_days)

    if "close" not in prices.columns:
        raise ValueError("Preisdaten muessen eine Spalte 'close' enthalten.")

    closes = prices["close"].to_numpy(dtype=float)
    returns = _window_returns_from_closes(closes, gap_window_days)
    if len(returns) == 0:
        raise ValueError("Fuer das historische Gap-Quantil wurden keine Fenster-Renditen berechnet.")

    losses = -returns
    loss_quantile = float(np.quantile(losses, float(gap_loss_quantile)))
    gap_threshold = -loss_quantile
    _validate_gap_threshold(gap_threshold)

    return float(gap_threshold)


def resolve_gap_threshold(
    args: argparse.Namespace,
    calibration_prices: pd.DataFrame,
) -> float:
    threshold_mode = getattr(args, "gap_threshold_mode", "fixed")

    if threshold_mode == "fixed":
        gap_threshold = float(getattr(args, "gap_threshold", DEFAULT_GAP_THRESHOLD))
        _validate_gap_threshold(gap_threshold)
        return gap_threshold

    if threshold_mode == "historical-quantile":
        return estimate_historical_gap_threshold(
            prices=calibration_prices,
            gap_loss_quantile=float(getattr(args, "gap_loss_quantile", 0.95)),
            gap_window_days=_resolve_gap_window_days(args),
        )

    raise ValueError("--gap-threshold-mode muss 'fixed' oder 'historical-quantile' sein.")


def btc_quantity_for_usdt_notional(S0: float, notional_usdt: float) -> float:
    if not math.isfinite(float(S0)) or float(S0) <= 0.0:
        raise ValueError("S0 muss fuer die Notional-Skalierung strikt positiv und endlich sein.")

    if not math.isfinite(float(notional_usdt)) or float(notional_usdt) <= 0.0:
        raise ValueError("notional_usdt muss strikt positiv und endlich sein.")

    return float(notional_usdt) / float(S0)


def _validate_backtest_inputs(args: argparse.Namespace) -> None:
    maturity_days = _resolve_backtest_maturity_days(args)
    gap_window_days = _resolve_gap_window_days(args)

    if maturity_days <= 0:
        raise ValueError("--maturity-days muss fuer den Backtest strikt positiv sein.")

    _validate_gap_window_days(gap_window_days, maturity_days)

    if args.trade_spacing_days <= 0:
        raise ValueError("--trade-spacing-days muss strikt positiv sein.")

    if args.lookback_days <= 1:
        raise ValueError("--lookback-days muss groesser als 1 sein.")

    if args.annualization <= 0:
        raise ValueError("--annualization muss strikt positiv sein.")

    notional_usdt = float(getattr(args, "notional_usdt", 1_000_000.0))
    if not math.isfinite(notional_usdt) or notional_usdt <= 0.0:
        raise ValueError("--notional-usdt muss endlich und strikt positiv sein.")

    if args.steps <= 0:
        raise ValueError("--steps muss strikt positiv sein.")

    if not 0.0 < args.training_fraction < 1.0:
        raise ValueError("--training-fraction muss zwischen 0.0 und 1.0 liegen.")

    if args.backtest_payoff_mode not in {"window-event", "daily-event"}:
        raise ValueError("--backtest-payoff-mode muss 'window-event' oder 'daily-event' sein.")

    threshold_mode = getattr(args, "gap_threshold_mode", "fixed")
    if threshold_mode == "fixed":
        _validate_gap_threshold(args.gap_threshold)
    elif threshold_mode == "historical-quantile":
        _validate_gap_loss_quantile(args.gap_loss_quantile)
    else:
        raise ValueError("--gap-threshold-mode muss 'fixed' oder 'historical-quantile' sein.")

    for name, value in {"r": 0.0 if args.r is None else args.r, "q": 0.0 if args.q is None else args.q}.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} muss endlich sein.")


def _window_event_gap_payoff_from_closes(
    closes: np.ndarray,
    start_idx: int,
    maturity_days: int,
    gap_threshold: float,
    gap_window_days: int,
) -> Dict[str, Any]:
    """
    Payoff for the project scenario: the option is active after the sale and
    pays on the first rolling window return below the threshold.
    """
    _validate_gap_window_days(gap_window_days, maturity_days)

    end_idx = start_idx + maturity_days
    if start_idx < 0 or end_idx >= len(closes):
        raise ValueError("Ungueltiges Auswertungsfenster fuer den Gap-Event-Payoff.")

    min_window_return: Optional[float] = None

    for idx in range(start_idx + int(gap_window_days), end_idx + 1):
        window_start_idx = idx - int(gap_window_days)
        previous_close = float(closes[window_start_idx])
        current_close = float(closes[idx])

        if previous_close <= 0 or current_close <= 0:
            raise ValueError("Alle Schlusskurse im Backtest-Fenster muessen strikt positiv sein.")

        window_return = current_close / previous_close - 1.0
        min_window_return = (
            window_return if min_window_return is None else min(min_window_return, window_return)
        )

        if window_return <= gap_threshold:
            return {
                "payoff": max(previous_close - current_close, 0.0),
                "event": True,
                "event_idx": idx,
                "event_window_start_idx": window_start_idx,
                "event_return": window_return,
                "min_window_return": min_window_return,
            }

    return {
        "payoff": 0.0,
        "event": False,
        "event_idx": None,
        "event_window_start_idx": None,
        "event_return": None,
        "min_window_return": 0.0 if min_window_return is None else min_window_return,
    }


def _daily_event_gap_payoff_from_closes(
    closes: np.ndarray,
    start_idx: int,
    maturity_days: int,
    gap_threshold: float,
) -> Dict[str, Any]:
    """
    Backward-compatible wrapper for the old one-day event definition.
    """
    result = _window_event_gap_payoff_from_closes(
        closes=closes,
        start_idx=start_idx,
        maturity_days=maturity_days,
        gap_threshold=gap_threshold,
        gap_window_days=1,
    )
    result["min_daily_return"] = result["min_window_return"]
    return result


def _terminal_gap_payoff_from_closes(
    closes: np.ndarray,
    start_idx: int,
    maturity_days: int,
    gap_threshold: float,
) -> Dict[str, Any]:
    """
    Formula-consistent terminal weekly gap put payoff.
    """
    end_idx = start_idx + maturity_days
    if start_idx < 0 or end_idx >= len(closes):
        raise ValueError("Ungueltiges Auswertungsfenster fuer den terminalen Gap-Payoff.")

    S0 = float(closes[start_idx])
    ST = float(closes[end_idx])
    k_trigger = S0 * (1.0 + gap_threshold)
    payoff = float(gap_payoff(ST, S0, k_trigger, "put"))

    min_daily_return: Optional[float] = None
    for idx in range(start_idx + 1, end_idx + 1):
        previous_close = float(closes[idx - 1])
        current_close = float(closes[idx])
        daily_return = current_close / previous_close - 1.0
        min_daily_return = daily_return if min_daily_return is None else min(min_daily_return, daily_return)

    return {
        "payoff": payoff,
        "event": payoff != 0.0,
        "event_idx": end_idx if payoff != 0.0 else None,
        "event_return": ST / S0 - 1.0 if payoff != 0.0 else None,
        "min_daily_return": 0.0 if min_daily_return is None else min_daily_return,
    }


def _realized_gap_payoff_from_closes(
    closes: np.ndarray,
    start_idx: int,
    maturity_days: int,
    gap_threshold: float,
    payoff_mode: str,
    gap_window_days: int = DEFAULT_GAP_WINDOW_DAYS,
) -> Dict[str, Any]:
    if payoff_mode == "window-event":
        return _window_event_gap_payoff_from_closes(
            closes, start_idx, maturity_days, gap_threshold, gap_window_days
        )

    if payoff_mode == "daily-event":
        return _daily_event_gap_payoff_from_closes(closes, start_idx, maturity_days, gap_threshold)

    if payoff_mode == "terminal":
        return _terminal_gap_payoff_from_closes(closes, start_idx, maturity_days, gap_threshold)

    raise ValueError("--backtest-payoff-mode muss 'window-event', 'daily-event' oder 'terminal' sein.")


def _bsm_put_trigger_probability(
    S0: float,
    k_trigger: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
) -> float:
    """
    Risk-neutral probability that a one-period put trigger is hit at maturity.
    """
    _validate_common_pricing_inputs(S0, S0, k_trigger, T, r, q, sigma, "put")

    if T == 0:
        return 1.0 if S0 < k_trigger else 0.0

    if sigma == 0:
        ST_det = S0 * math.exp((r - q) * T)
        return 1.0 if ST_det < k_trigger else 0.0

    sqrt_T = math.sqrt(T)
    d1 = (
        math.log(S0 / k_trigger)
        + (r - q + 0.5 * sigma * sigma) * T
    ) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    probability = norm_cdf(-d2)

    return min(max(float(probability), 0.0), 1.0)


def _bsm_put_no_trigger_discounted_price_factor(
    S0: float,
    k_trigger: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
) -> float:
    """
    Discounted expected next-day price ratio conditional on no put trigger:
    exp(-rT) * E[(S_T / S0) * 1{S_T >= K_trigger}].
    """
    _validate_common_pricing_inputs(S0, S0, k_trigger, T, r, q, sigma, "put")

    if T == 0:
        return 1.0 if S0 >= k_trigger else 0.0

    if sigma == 0:
        ST_det = S0 * math.exp((r - q) * T)
        return math.exp(-r * T) * (ST_det / S0) if ST_det >= k_trigger else 0.0

    sqrt_T = math.sqrt(T)
    d1 = (
        math.log(S0 / k_trigger)
        + (r - q + 0.5 * sigma * sigma) * T
    ) / (sigma * sqrt_T)

    factor = math.exp(-q * T) * norm_cdf(d1)
    if not math.isfinite(factor):
        raise ValueError("Diskontierter Nicht-Trigger-Preisfaktor ist nicht endlich.")

    return max(float(factor), 0.0)


def _crr_put_trigger_probability(
    S0: float,
    k_trigger: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    steps: int,
) -> float:
    """
    Risk-neutral terminal trigger probability in the CRR tree.
    """
    _validate_common_pricing_inputs(S0, S0, k_trigger, T, r, q, sigma, "put")

    if steps <= 0:
        raise ValueError("steps muss strikt positiv sein.")

    if T == 0:
        return 1.0 if S0 < k_trigger else 0.0

    if sigma == 0:
        ST_det = S0 * math.exp((r - q) * T)
        return 1.0 if ST_det < k_trigger else 0.0

    effective_steps = _find_valid_crr_steps(
        initial_steps=steps,
        T=T,
        r=r,
        q=q,
        sigma=sigma,
        max_steps=1_000_000,
    )

    dt = T / float(effective_steps)
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)

    j = np.arange(effective_steps + 1, dtype=np.float64)
    log_ST = (
        math.log(S0)
        + j * math.log(u)
        + (float(effective_steps) - j) * math.log(d)
    )
    ST = np.exp(log_ST)
    values = np.where(ST < k_trigger, 1.0, 0.0).astype(np.float64)

    for _ in range(effective_steps - 1, -1, -1):
        values = p * values[1:] + (1.0 - p) * values[:-1]

    probability = float(values[0])
    return min(max(probability, 0.0), 1.0)


def _crr_put_no_trigger_discounted_price_factor(
    S0: float,
    k_trigger: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    steps: int,
) -> float:
    """
    CRR value of exp(-rT) * E[(S_T / S0) * 1{S_T >= K_trigger}].
    """
    _validate_common_pricing_inputs(S0, S0, k_trigger, T, r, q, sigma, "put")

    if steps <= 0:
        raise ValueError("steps muss strikt positiv sein.")

    if T == 0:
        return 1.0 if S0 >= k_trigger else 0.0

    if sigma == 0:
        ST_det = S0 * math.exp((r - q) * T)
        return math.exp(-r * T) * (ST_det / S0) if ST_det >= k_trigger else 0.0

    effective_steps = _find_valid_crr_steps(
        initial_steps=steps,
        T=T,
        r=r,
        q=q,
        sigma=sigma,
        max_steps=1_000_000,
    )

    dt = T / float(effective_steps)
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    discount = math.exp(-r * dt)

    j = np.arange(effective_steps + 1, dtype=np.float64)
    log_ST = (
        math.log(S0)
        + j * math.log(u)
        + (float(effective_steps) - j) * math.log(d)
    )
    ST = np.exp(log_ST)
    values = np.where(ST >= k_trigger, ST / float(S0), 0.0).astype(np.float64)

    for _ in range(effective_steps - 1, -1, -1):
        values = discount * (p * values[1:] + (1.0 - p) * values[:-1])

    factor = float(values[0])
    if not math.isfinite(factor):
        raise ValueError("CRR-Nicht-Trigger-Preisfaktor ist nicht endlich.")

    return max(factor, 0.0)


def _first_window_trigger_multiplier(
    discounted_no_trigger_price_factor: float,
    maturity_days: int,
    gap_window_days: int,
) -> float:
    """
    Multiplier for a product that can trigger on the first rolling window event.

    Each term represents another candidate window payoff after all previous
    candidate windows did not trigger. The factor includes both discounting and
    the expected observation-window price ratio under no trigger.
    """
    if maturity_days <= 0:
        raise ValueError("maturity_days muss strikt positiv sein.")

    _validate_gap_window_days(gap_window_days, maturity_days)

    factor = float(discounted_no_trigger_price_factor)
    if not math.isfinite(factor) or factor < 0.0:
        raise ValueError("discounted_no_trigger_price_factor muss endlich und nicht negativ sein.")

    trigger_windows = int(maturity_days) - int(gap_window_days) + 1
    return float(sum(factor ** window for window in range(trigger_windows)))


def _first_daily_trigger_multiplier(
    discounted_no_trigger_price_factor: float,
    maturity_days: int,
) -> float:
    """
    Backward-compatible one-day trigger multiplier.
    """
    return _first_window_trigger_multiplier(
        discounted_no_trigger_price_factor=discounted_no_trigger_price_factor,
        maturity_days=maturity_days,
        gap_window_days=1,
    )


def price_window_return_gap_put_analytic(
    S0: float,
    gap_threshold: float,
    maturity_days: int,
    gap_window_days: int,
    r: float,
    q: float,
    sigma: float,
    annualization: int,
) -> Dict[str, Any]:
    """
    Analytical price for the product whose trigger is a rolling window return,
    not the whole-period return.
    """
    _validate_gap_threshold(gap_threshold)
    _validate_gap_window_days(gap_window_days, maturity_days)

    if annualization <= 0:
        raise ValueError("annualization muss strikt positiv sein.")

    window_T = float(gap_window_days) / float(annualization)
    k_payoff = float(S0)
    k_trigger = float(S0) * (1.0 + float(gap_threshold))
    window_price = price_gap_analytic(
        S0=S0,
        k_payoff=k_payoff,
        k_trigger=k_trigger,
        T=window_T,
        r=r,
        q=q,
        sigma=sigma,
        option_type="put",
    )
    event_probability = _bsm_put_trigger_probability(
        S0=S0,
        k_trigger=k_trigger,
        T=window_T,
        r=r,
        q=q,
        sigma=sigma,
    )
    no_trigger_price_factor = _bsm_put_no_trigger_discounted_price_factor(
        S0=S0,
        k_trigger=k_trigger,
        T=window_T,
        r=r,
        q=q,
        sigma=sigma,
    )
    multiplier = _first_window_trigger_multiplier(
        discounted_no_trigger_price_factor=no_trigger_price_factor,
        maturity_days=maturity_days,
        gap_window_days=gap_window_days,
    )

    return {
        "premium": window_price * multiplier,
        "window_premium": window_price,
        "window_event_probability": event_probability,
        "discounted_no_trigger_price_factor": no_trigger_price_factor,
        "first_trigger_multiplier": multiplier,
        "window_T": window_T,
        "trigger_windows": int(maturity_days) - int(gap_window_days) + 1,
    }


def price_daily_return_gap_put_analytic(
    S0: float,
    gap_threshold: float,
    maturity_days: int,
    r: float,
    q: float,
    sigma: float,
    annualization: int,
) -> Dict[str, Any]:
    """
    Backward-compatible analytical price for one-day trigger windows.
    """
    estimate = price_window_return_gap_put_analytic(
        S0=S0,
        gap_threshold=gap_threshold,
        maturity_days=maturity_days,
        gap_window_days=1,
        r=r,
        q=q,
        sigma=sigma,
        annualization=annualization,
    )
    estimate["one_day_premium"] = estimate["window_premium"]
    estimate["one_day_event_probability"] = estimate["window_event_probability"]
    estimate["one_day_T"] = estimate["window_T"]
    return estimate


def price_window_return_gap_put_crr(
    S0: float,
    gap_threshold: float,
    maturity_days: int,
    gap_window_days: int,
    r: float,
    q: float,
    sigma: float,
    annualization: int,
    steps: int,
) -> Dict[str, Any]:
    """
    CRR price for the product whose trigger is a rolling window return, not the
    whole-period return.
    """
    _validate_gap_threshold(gap_threshold)
    _validate_gap_window_days(gap_window_days, maturity_days)

    if annualization <= 0:
        raise ValueError("annualization muss strikt positiv sein.")

    window_T = float(gap_window_days) / float(annualization)
    k_payoff = float(S0)
    k_trigger = float(S0) * (1.0 + float(gap_threshold))
    window_price = price_gap_crr(
        S0=S0,
        k_payoff=k_payoff,
        k_trigger=k_trigger,
        T=window_T,
        r=r,
        q=q,
        sigma=sigma,
        option_type="put",
        steps=steps,
    )
    event_probability = _crr_put_trigger_probability(
        S0=S0,
        k_trigger=k_trigger,
        T=window_T,
        r=r,
        q=q,
        sigma=sigma,
        steps=steps,
    )
    no_trigger_price_factor = _crr_put_no_trigger_discounted_price_factor(
        S0=S0,
        k_trigger=k_trigger,
        T=window_T,
        r=r,
        q=q,
        sigma=sigma,
        steps=steps,
    )
    multiplier = _first_window_trigger_multiplier(
        discounted_no_trigger_price_factor=no_trigger_price_factor,
        maturity_days=maturity_days,
        gap_window_days=gap_window_days,
    )

    return {
        "premium": window_price * multiplier,
        "window_premium": window_price,
        "window_event_probability": event_probability,
        "discounted_no_trigger_price_factor": no_trigger_price_factor,
        "first_trigger_multiplier": multiplier,
        "window_T": window_T,
        "trigger_windows": int(maturity_days) - int(gap_window_days) + 1,
    }


def price_daily_return_gap_put_crr(
    S0: float,
    gap_threshold: float,
    maturity_days: int,
    r: float,
    q: float,
    sigma: float,
    annualization: int,
    steps: int,
) -> Dict[str, Any]:
    """
    Backward-compatible CRR price for one-day trigger windows.
    """
    estimate = price_window_return_gap_put_crr(
        S0=S0,
        gap_threshold=gap_threshold,
        maturity_days=maturity_days,
        gap_window_days=1,
        r=r,
        q=q,
        sigma=sigma,
        annualization=annualization,
        steps=steps,
    )
    estimate["one_day_premium"] = estimate["window_premium"]
    estimate["one_day_event_probability"] = estimate["window_event_probability"]
    estimate["one_day_T"] = estimate["window_T"]
    return estimate


def _empirical_estimate_from_payoff_ratios(
    payoff_ratios: list[float],
    event_flags: list[bool],
    S0: float,
    r: float,
    T: float,
) -> Dict[str, Any]:
    if S0 <= 0:
        raise ValueError("S0 muss strikt positiv sein.")

    if T < 0:
        raise ValueError("T darf nicht negativ sein.")

    if len(payoff_ratios) != len(event_flags):
        raise ValueError("payoff_ratios und event_flags muessen gleich lang sein.")

    if not payoff_ratios:
        raise ValueError("Empirischer Ansatz konnte keine historischen Fenster auswerten.")

    clean_ratios = [float(value) for value in payoff_ratios]
    if not all(math.isfinite(value) for value in clean_ratios):
        raise ValueError("Historische Payoff-Ratios enthalten nicht-endliche Werte.")

    mean_payoff_ratio = float(np.mean(clean_ratios))
    event_count = int(sum(bool(flag) for flag in event_flags))
    event_probability = event_count / float(len(clean_ratios))
    event_payoff_ratios = [
        ratio for ratio, event in zip(clean_ratios, event_flags) if bool(event)
    ]
    average_event_payoff_ratio = (
        float(np.mean(event_payoff_ratios)) if event_payoff_ratios else 0.0
    )
    discount_factor = math.exp(-float(r) * float(T))
    premium = float(S0) * mean_payoff_ratio * discount_factor

    if not math.isfinite(premium):
        raise ValueError("Empirische Gap-Praemie ist nicht endlich.")

    return {
        "premium": premium,
        "calibration_windows": int(len(clean_ratios)),
        "event_count": event_count,
        "event_probability": event_probability,
        "mean_payoff_ratio": mean_payoff_ratio,
        "average_event_payoff_ratio": average_event_payoff_ratio,
        "discount_factor": discount_factor,
    }


def estimate_empirical_terminal_gap_premium(
    calibration_prices: pd.DataFrame,
    S0: float,
    k_payoff: float,
    k_trigger: float,
    maturity_days: int,
    r: float,
    T: float,
    option_type: str,
) -> Dict[str, Any]:
    """
    Historical estimator for the formula-consistent terminal Gap option.

    For each historical window available at the pricing date, the method scales
    K_payoff and K_trigger by the historical start price, computes the realized
    terminal Gap payoff, averages payoff ratios, and applies the average ratio
    to today's S0.
    """
    _validate_common_pricing_inputs(
        S0=S0,
        k_payoff=k_payoff,
        k_trigger=k_trigger,
        T=T,
        r=r,
        q=0.0,
        sigma=0.0,
        option_type=option_type,
    )

    if maturity_days < 0:
        raise ValueError("maturity_days darf nicht negativ sein.")

    if "close" not in calibration_prices.columns:
        raise ValueError("Kalibrierungsdaten muessen eine Spalte 'close' enthalten.")

    if maturity_days == 0:
        payoff = float(gap_payoff(S0, k_payoff, k_trigger, option_type))
        event = (S0 > k_trigger) if option_type == "call" else (S0 < k_trigger)
        ratio = payoff / float(S0)
        estimate = _empirical_estimate_from_payoff_ratios(
            payoff_ratios=[ratio],
            event_flags=[event],
            S0=S0,
            r=r,
            T=T,
        )
        estimate["calibration_windows"] = 0
        return estimate

    closes = calibration_prices["close"].to_numpy(dtype=float)

    if len(closes) <= maturity_days:
        raise ValueError(
            "Nicht genug Kalibrierungsdaten fuer den empirischen Ansatz. "
            f"Vorhanden: {len(closes)}, benoetigt: mehr als {maturity_days}."
        )

    k_payoff_ratio = float(k_payoff) / float(S0)
    k_trigger_ratio = float(k_trigger) / float(S0)
    payoff_ratios: list[float] = []
    event_flags: list[bool] = []

    for start_idx in range(0, len(closes) - maturity_days):
        historical_S0 = float(closes[start_idx])
        historical_ST = float(closes[start_idx + maturity_days])

        if historical_S0 <= 0 or historical_ST <= 0:
            raise ValueError("Alle historischen Schlusskurse muessen strikt positiv sein.")

        historical_k_payoff = historical_S0 * k_payoff_ratio
        historical_k_trigger = historical_S0 * k_trigger_ratio
        payoff = float(
            gap_payoff(
                historical_ST,
                historical_k_payoff,
                historical_k_trigger,
                option_type,
            )
        )
        event = (
            historical_ST > historical_k_trigger
            if option_type == "call"
            else historical_ST < historical_k_trigger
        )

        payoff_ratios.append(payoff / historical_S0)
        event_flags.append(bool(event))

    return _empirical_estimate_from_payoff_ratios(
        payoff_ratios=payoff_ratios,
        event_flags=event_flags,
        S0=S0,
        r=r,
        T=T,
    )


def estimate_empirical_gap_premium_details(
    calibration_prices: pd.DataFrame,
    S0: float,
    gap_threshold: float,
    maturity_days: int,
    r: float,
    T: float,
    payoff_mode: str,
    gap_window_days: int = DEFAULT_GAP_WINDOW_DAYS,
) -> Dict[str, Any]:
    """
    Historical estimator for expected payout.

    It scans all historical windows available at the sale date, computes the
    same payoff definition used in the backtest, scales the historical payoff by
    the historical start price, and applies the mean payoff ratio to today's S0.
    """
    _validate_gap_threshold(gap_threshold)
    if payoff_mode == "window-event":
        _validate_gap_window_days(gap_window_days, maturity_days)

    if maturity_days <= 0:
        raise ValueError("maturity_days muss strikt positiv sein.")

    if "close" not in calibration_prices.columns:
        raise ValueError("Kalibrierungsdaten muessen eine Spalte 'close' enthalten.")

    closes = calibration_prices["close"].to_numpy(dtype=float)

    if len(closes) <= maturity_days:
        raise ValueError(
            "Nicht genug Kalibrierungsdaten fuer den empirischen Ansatz. "
            f"Vorhanden: {len(closes)}, benoetigt: mehr als {maturity_days}."
        )

    payoff_ratios: list[float] = []
    event_flags: list[bool] = []
    for start_idx in range(0, len(closes) - maturity_days):
        start_price = float(closes[start_idx])
        if start_price <= 0:
            raise ValueError("Alle historischen Startpreise muessen strikt positiv sein.")

        realized = _realized_gap_payoff_from_closes(
            closes=closes,
            start_idx=start_idx,
            maturity_days=maturity_days,
            gap_threshold=gap_threshold,
            payoff_mode=payoff_mode,
            gap_window_days=gap_window_days,
        )
        payoff_ratios.append(float(realized["payoff"]) / start_price)
        event_flags.append(bool(realized["event"]))

    return _empirical_estimate_from_payoff_ratios(
        payoff_ratios=payoff_ratios,
        event_flags=event_flags,
        S0=S0,
        r=r,
        T=T,
    )


def estimate_empirical_gap_premium(
    calibration_prices: pd.DataFrame,
    S0: float,
    gap_threshold: float,
    maturity_days: int,
    r: float,
    T: float,
    payoff_mode: str,
    gap_window_days: int = DEFAULT_GAP_WINDOW_DAYS,
) -> float:
    """
    Backward-compatible price-only wrapper for the empirical backtest estimator.
    """
    return float(
        estimate_empirical_gap_premium_details(
            calibration_prices=calibration_prices,
            S0=S0,
            gap_threshold=gap_threshold,
            maturity_days=maturity_days,
            r=r,
            T=T,
            payoff_mode=payoff_mode,
            gap_window_days=gap_window_days,
        )["premium"]
    )


def run_backtest(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Runs the rolling weekly seller backtest on the local SQLite OHLCV database.
    """
    _validate_backtest_inputs(args)

    maturity_days = _resolve_backtest_maturity_days(args)
    gap_window_days = _resolve_gap_window_days(args)
    r = 0.0 if args.r is None else float(args.r)
    q = 0.0 if args.q is None else float(args.q)
    annualization = int(args.annualization)
    T = float(maturity_days) / float(annualization)
    notional_usdt = float(getattr(args, "notional_usdt", 1_000_000.0))

    daily_prices = load_daily_closes_from_sqlite(
        db_path=args.db,
        symbol=args.symbol,
        interval=args.interval,
        min_hours_per_day=args.min_hours_per_day,
    )

    if len(daily_prices) < max(30, maturity_days * 4):
        raise ValueError(
            "Zu wenige Tages-Schlusskurse fuer einen sinnvollen Backtest. "
            f"Vorhanden: {len(daily_prices)}."
        )

    split_idx = int(math.floor(len(daily_prices) * float(args.training_fraction)))
    split_idx = max(2, min(split_idx, len(daily_prices) - maturity_days - 1))

    if split_idx <= maturity_days:
        raise ValueError("Trainingsabschnitt ist zu kurz fuer den gewaehlten Backtest.")

    closes = daily_prices["close"].to_numpy(dtype=float)
    rows: list[Dict[str, Any]] = []

    for trade_number, sale_idx in enumerate(
        range(split_idx, len(daily_prices) - maturity_days, int(args.trade_spacing_days)),
        start=1,
    ):
        calibration = daily_prices.iloc[: sale_idx + 1].loc[:, ["date", "close"]].copy()
        effective_lookback_days = min(int(args.lookback_days), len(calibration) - 1)

        if effective_lookback_days < 2:
            raise ValueError("Nicht genug Kalibrierungsdaten fuer historische Volatilitaet.")

        gap_threshold = resolve_gap_threshold(args, calibration)
        S0 = float(closes[sale_idx])
        btc_quantity = btc_quantity_for_usdt_notional(S0, notional_usdt)
        k_payoff = S0
        k_trigger = S0 * (1.0 + gap_threshold)
        sigma = estimate_historical_volatility(
            prices=calibration,
            lookback_days=effective_lookback_days,
            annualization=int(args.annualization),
        )

        analytical_estimate = price_window_return_gap_put_analytic(
            S0=S0,
            gap_threshold=gap_threshold,
            maturity_days=maturity_days,
            gap_window_days=gap_window_days,
            r=r,
            q=q,
            sigma=sigma,
            annualization=annualization,
        )
        crr_estimate = price_window_return_gap_put_crr(
            S0=S0,
            gap_threshold=gap_threshold,
            maturity_days=maturity_days,
            gap_window_days=gap_window_days,
            r=r,
            q=q,
            sigma=sigma,
            annualization=annualization,
            steps=int(args.steps),
        )
        analytical_price_per_btc = float(analytical_estimate["premium"])
        crr_price_per_btc = float(crr_estimate["premium"])
        empirical_estimate = estimate_empirical_gap_premium_details(
            calibration_prices=calibration,
            S0=S0,
            gap_threshold=gap_threshold,
            maturity_days=maturity_days,
            gap_window_days=gap_window_days,
            r=r,
            T=T,
            payoff_mode=args.backtest_payoff_mode,
        )
        empirical_price_per_btc = float(empirical_estimate["premium"])

        realized = _realized_gap_payoff_from_closes(
            closes=closes,
            start_idx=sale_idx,
            maturity_days=maturity_days,
            gap_threshold=gap_threshold,
            payoff_mode=args.backtest_payoff_mode,
            gap_window_days=gap_window_days,
        )
        realized_payoff_per_btc = float(realized["payoff"])
        analytical_price = analytical_price_per_btc * btc_quantity
        crr_price = crr_price_per_btc * btc_quantity
        empirical_price = empirical_price_per_btc * btc_quantity
        realized_payoff = realized_payoff_per_btc * btc_quantity

        event_idx = realized["event_idx"]
        rows.append(
            {
                "trade_number": trade_number,
                "sale_date": daily_prices["date"].iloc[sale_idx],
                "expiry_date": daily_prices["date"].iloc[sale_idx + maturity_days],
                "event_date": daily_prices["date"].iloc[event_idx] if event_idx is not None else pd.NaT,
                "S0": S0,
                "notional_usdt": notional_usdt,
                "btc_quantity": btc_quantity,
                "K_payoff": k_payoff,
                "K_trigger": k_trigger,
                "gap_threshold_mode": getattr(args, "gap_threshold_mode", "fixed"),
                "gap_loss_quantile": (
                    float(getattr(args, "gap_loss_quantile", 0.95))
                    if getattr(args, "gap_threshold_mode", "fixed") == "historical-quantile"
                    else None
                ),
                "gap_threshold": gap_threshold,
                "maturity_days": maturity_days,
                "gap_window_days": gap_window_days,
                "effective_lookback_days": effective_lookback_days,
                "historical_volatility_sigma": sigma,
                "analytic_premium_per_btc": analytical_price_per_btc,
                "crr_premium_per_btc": crr_price_per_btc,
                "empirical_premium_per_btc": empirical_price_per_btc,
                "analytic_premium": analytical_price,
                "crr_premium": crr_price,
                "empirical_premium": empirical_price,
                "analytic_window_premium": float(analytical_estimate["window_premium"]),
                "crr_window_premium": float(crr_estimate["window_premium"]),
                "analytic_window_event_probability": float(
                    analytical_estimate["window_event_probability"]
                ),
                "crr_window_event_probability": float(
                    crr_estimate["window_event_probability"]
                ),
                "analytic_trigger_windows": int(analytical_estimate["trigger_windows"]),
                "crr_trigger_windows": int(crr_estimate["trigger_windows"]),
                "analytic_discounted_no_trigger_price_factor": float(
                    analytical_estimate["discounted_no_trigger_price_factor"]
                ),
                "crr_discounted_no_trigger_price_factor": float(
                    crr_estimate["discounted_no_trigger_price_factor"]
                ),
                "analytic_first_trigger_multiplier": float(
                    analytical_estimate["first_trigger_multiplier"]
                ),
                "crr_first_trigger_multiplier": float(
                    crr_estimate["first_trigger_multiplier"]
                ),
                "empirical_calibration_windows": int(empirical_estimate["calibration_windows"]),
                "empirical_event_count": int(empirical_estimate["event_count"]),
                "empirical_event_probability": float(empirical_estimate["event_probability"]),
                "empirical_expected_payoff_ratio": float(empirical_estimate["mean_payoff_ratio"]),
                "empirical_average_event_payoff_ratio": float(
                    empirical_estimate["average_event_payoff_ratio"]
                ),
                "realized_gap_payoff_per_btc": realized_payoff_per_btc,
                "realized_gap_payoff": realized_payoff,
                "gap_event": bool(realized["event"]),
                "event_return": realized["event_return"],
                "event_window_start_date": (
                    daily_prices["date"].iloc[realized["event_window_start_idx"]]
                    if realized.get("event_window_start_idx") is not None
                    else pd.NaT
                ),
                "min_gap_window_return": realized.get("min_window_return"),
                "analytic_seller_pnl": analytical_price - realized_payoff,
                "crr_seller_pnl": crr_price - realized_payoff,
                "empirical_seller_pnl": empirical_price - realized_payoff,
            }
        )

    if not rows:
        raise ValueError("Backtest erzeugte keine Trades. Bitte Zeitraum oder Laufzeit pruefen.")

    trades = pd.DataFrame(rows)
    method_columns = {
        "analytic": "analytic_premium",
        "crr": "crr_premium",
        "empirical": "empirical_premium",
    }
    event_probability_columns = {
        "analytic": "analytic_window_event_probability",
        "crr": "crr_window_event_probability",
        "empirical": "empirical_event_probability",
    }
    summary_rows = []
    total_realized_payoff = float(trades["realized_gap_payoff"].sum())

    for method, premium_col in method_columns.items():
        total_premium = float(trades[premium_col].sum())
        event_probability_col = event_probability_columns[method]
        summary_rows.append(
            {
                "method": method,
                "trades": int(len(trades)),
                "gap_events": int(trades["gap_event"].sum()),
                "total_premium": total_premium,
                "total_realized_gap_payoff": total_realized_payoff,
                "seller_pnl": total_premium - total_realized_payoff,
                "average_premium": float(trades[premium_col].mean()),
                "average_realized_gap_payoff": float(trades["realized_gap_payoff"].mean()),
                "average_model_event_probability": float(trades[event_probability_col].mean()),
                "average_gap_threshold": float(trades["gap_threshold"].mean()),
                "min_gap_threshold": float(trades["gap_threshold"].min()),
                "max_gap_threshold": float(trades["gap_threshold"].max()),
            }
        )

    summary = pd.DataFrame(summary_rows)

    return {
        "daily_prices": daily_prices,
        "trades": trades,
        "summary": summary,
        "parameters": {
            "db": args.db,
            "symbol": args.symbol,
            "interval": args.interval,
            "training_fraction": float(args.training_fraction),
            "training_days": int(split_idx + 1),
            "backtest_days": int(len(daily_prices) - split_idx - 1),
            "maturity_days": maturity_days,
            "gap_window_days": gap_window_days,
            "trade_spacing_days": int(args.trade_spacing_days),
            "notional_usdt": notional_usdt,
            "gap_threshold_mode": getattr(args, "gap_threshold_mode", "fixed"),
            "gap_threshold": (
                float(args.gap_threshold)
                if getattr(args, "gap_threshold_mode", "fixed") == "fixed"
                else None
            ),
            "gap_loss_quantile": (
                float(getattr(args, "gap_loss_quantile", 0.95))
                if getattr(args, "gap_threshold_mode", "fixed") == "historical-quantile"
                else None
            ),
            "average_gap_threshold": float(trades["gap_threshold"].mean()),
            "min_gap_threshold": float(trades["gap_threshold"].min()),
            "max_gap_threshold": float(trades["gap_threshold"].max()),
            "payoff_mode": args.backtest_payoff_mode,
            "r": r,
            "q": q,
            "annualization": annualization,
            "steps": int(args.steps),
        },
    }


def _format_value(value: Any) -> str:
    if value is None:
        return "n/a"

    if isinstance(value, float):
        return f"{value:.12g}"

    return str(value)


def print_summary(results: Dict[str, Any]) -> None:
    """
    Gibt eine gut lesbare Zusammenfassung auf stdout aus.
    """
    for key, value in results.items():
        print(f"{key}: {_format_value(value)}")


def write_results_csv(results: Dict[str, Any], out_path: str) -> None:
    """
    Schreibt die Ergebnisfelder als einzeilige CSV.
    """
    if not out_path:
        raise ValueError("Ausgabepfad für Ergebnis-CSV fehlt.")

    output = Path(out_path)
    if output.parent and str(output.parent) != ".":
        output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results.keys()))
        writer.writeheader()
        writer.writerow(results)


def print_backtest_summary(results: Dict[str, Any]) -> None:
    """
    Prints the central backtest totals for the option seller.
    """
    params = results["parameters"]
    daily_prices = results["daily_prices"]
    trades = results["trades"]
    summary = results["summary"]

    start_date = daily_prices["date"].iloc[0]
    end_date = daily_prices["date"].iloc[-1]
    first_sale = trades["sale_date"].iloc[0]
    last_expiry = trades["expiry_date"].iloc[-1]

    print("Backtest summary")
    print(f"Database: {params['db']}")
    print(f"Underlying: {params['symbol']} ({params['interval']})")
    print(f"Notional: {params['notional_usdt']:.8g} USDT")
    print(f"Daily data range: {start_date} to {end_date} ({len(daily_prices)} days)")
    print(f"Backtest range: {first_sale} to {last_expiry} ({len(trades)} weekly trades)")
    print(f"Payoff mode: {params['payoff_mode']}")
    print(f"Gap window: {params['gap_window_days']} days")
    if params["gap_threshold_mode"] == "historical-quantile":
        print(
            f"Gap threshold: rolling {params['gap_loss_quantile']:.0%} "
            f"{params['gap_window_days']}-day loss quantile "
            f"(avg={params['average_gap_threshold']:.2%}, "
            f"min={params['min_gap_threshold']:.2%}, "
            f"max={params['max_gap_threshold']:.2%})"
        )
    else:
        print(f"Gap threshold: {params['gap_threshold']:.2%}")
    print(f"Risk-free rate r: {params['r']:.6g}")
    print(f"Dividend yield q: {params['q']:.6g}")
    print()
    print("Method totals for configured USDT notional")
    for _, row in summary.iterrows():
        line = (
            f"{row['method']}: "
            f"premium={row['total_premium']:.8g}, "
            f"realized_gap_payoff={row['total_realized_gap_payoff']:.8g}, "
            f"seller_pnl={row['seller_pnl']:.8g}, "
            f"gap_events={int(row['gap_events'])}/{int(row['trades'])}, "
            f"avg_model_event_prob={row['average_model_event_probability']:.8g}"
        )
        print(line)


def write_backtest_csv(results: Dict[str, Any], out_path: str) -> tuple[Path, Path]:
    """
    Writes detailed trades to out_path and aggregate method totals next to it.
    """
    if not out_path:
        raise ValueError("Ausgabepfad fuer Backtest-CSV fehlt.")

    output = Path(out_path)
    if output.parent and str(output.parent) != ".":
        output.parent.mkdir(parents=True, exist_ok=True)

    summary_output = output.with_name(f"{output.stem}_summary{output.suffix or '.csv'}")
    results["trades"].to_csv(output, index=False)
    results["summary"].to_csv(summary_output, index=False)

    return output, summary_output


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Gap-Option-Pricing-Tool mit analytischer Reiner-Rubinstein-/Black-Scholes-Gap-Formel "
            "CRR-Binomialbaum und empirischem historischen Gap-Payoff-Estimator."
        )
    )

    parser.add_argument(
        "--backtest",
        action="store_true",
        help="Fuehrt den rollierenden Wochen-Backtest mit der lokalen SQLite-Datenbank aus.",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=DEFAULT_DB,
        help=f"SQLite-Datenbank fuer Pricing/Backtest. Default: {DEFAULT_DB}.",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=DEFAULT_SYMBOL,
        help=f"Symbol in der SQLite-OHLCV-Tabelle. Default: {DEFAULT_SYMBOL}.",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default=DEFAULT_INTERVAL,
        help=f"Intervall in der SQLite-OHLCV-Tabelle. Default: {DEFAULT_INTERVAL}.",
    )
    parser.add_argument(
        "--gap-threshold-mode",
        choices=["fixed", "historical-quantile"],
        default=DEFAULT_GAP_THRESHOLD_MODE,
        help=(
            "fixed nutzt --gap-threshold; historical-quantile nutzt das rollierende "
            "--gap-loss-quantile der historischen Fenster-Verluste. Default: fixed."
        ),
    )
    parser.add_argument(
        "--gap-threshold",
        type=float,
        default=DEFAULT_GAP_THRESHOLD,
        help="Feste Gap-Schwelle, z.B. -0.10 fuer -10%%. Nur bei --gap-threshold-mode fixed.",
    )
    parser.add_argument(
        "--gap-loss-quantile",
        type=float,
        default=0.95,
        help=(
            "Quantil der historischen Fenster-Verluste fuer den Trigger. "
            "0.95 entspricht dem 5%%-Quantil der Fenster-Renditen. Default: 0.95."
        ),
    )
    parser.add_argument(
        "--gap-window-days",
        type=int,
        default=DEFAULT_GAP_WINDOW_DAYS,
        help="Beobachtungsfenster fuer den Gap-Trigger in Tagen. Default: 2.",
    )
    parser.add_argument(
        "--training-fraction",
        type=float,
        default=0.5,
        help="Anteil der Tageshistorie fuer initiales Training/Kalibrierung. Default: 0.5.",
    )
    parser.add_argument(
        "--trade-spacing-days",
        type=int,
        default=7,
        help="Abstand zwischen zwei verkauften Optionen im Backtest. Default: 7.",
    )
    parser.add_argument(
        "--notional-usdt",
        type=float,
        default=1_000_000.0,
        help="USDT-Notional je verkaufter Wochenoption. Default: 1000000.",
    )
    parser.add_argument(
        "--min-hours-per-day",
        type=int,
        default=DEFAULT_MIN_INTRADAY_BARS_PER_DAY,
        help=(
            "Mindestanzahl Intraday-Kerzen fuer einen gueltigen Tages-Close. "
            "Default: 6 fuer 4h-Daten."
        ),
    )
    parser.add_argument(
        "--backtest-payoff-mode",
        choices=["window-event", "daily-event"],
        default="window-event",
        help=(
            "window-event zahlt beim ersten Fensterverlust unter der Schwelle. "
            "daily-event ist der alte 1-Tagesmodus. Default: window-event."
        ),
    )
    parser.add_argument(
        "--prices",
        type=str,
        required=False,
        help="Optional: CSV mit Spalten date und close. Ohne --prices wird --db genutzt.",
    )
    parser.add_argument("--rates", type=str, required=False, help="Optional: CSV mit Spalten date und rate.")
    parser.add_argument(
        "--dividends",
        type=str,
        required=False,
        help="Optional: CSV mit Spalten date und dividend_yield.",
    )
    parser.add_argument(
        "--r",
        type=float,
        required=False,
        help="Optional: annualisierter risikofreier Zinssatz, falls kein rates-CSV genutzt wird.",
    )
    parser.add_argument(
        "--q",
        type=float,
        required=False,
        help="Optional: annualisierte Dividendenrendite, falls kein dividends-CSV genutzt wird.",
    )
    parser.add_argument(
        "--k-payoff",
        type=float,
        required=False,
        help="Optionaler Legacy-Parameter fuer terminale Hilfsfunktionen; im Projekt-Pricing nicht genutzt.",
    )
    parser.add_argument(
        "--k-trigger",
        type=float,
        required=False,
        help="Optionaler Legacy-Parameter fuer terminale Hilfsfunktionen; im Projekt-Pricing nicht genutzt.",
    )
    parser.add_argument(
        "--maturity-days",
        type=int,
        required=False,
        help="Restlaufzeit in Kalendertagen. Default im Projekt-Pricing/Backtest: 7.",
    )
    parser.add_argument(
        "--option-type",
        choices=["call", "put"],
        required=False,
        help="Optional; die Projekt-Gap-Option ist put-artig wegen negativer Fenster-Rendite.",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=252,
        help=(
            "Optional: Fenster fuer historische Volatilitaet. "
            "Der empirische Ansatz nutzt alle bis zum Bewertungszeitpunkt verfuegbaren Fenster. "
            "Default: 252."
        ),
    )
    parser.add_argument(
        "--annualization",
        type=int,
        default=365,
        help="Optional: Annualisierungsfaktor fuer taegliche Returns. Default: 365.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="Optional: Anzahl CRR-Baumschritte. Default: 1000.",
    )
    parser.add_argument(
        "--rate-mode",
        choices=["latest", "average"],
        default="latest",
        help="Optional: Auswahlmodus für r/q-Zeitreihen. Default: latest.",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=False,
        help="Optional: Pfad für Ergebnis-CSV.",
    )
    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Führt einfache Unit-Tests aus und beendet das Programm.",
    )

    return parser


def _require_pricing_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.option_type == "call":
        parser.error(
            "Die Projekt-Gap-Option bezieht sich auf negative Fenster-Renditen; "
            "bitte --option-type put verwenden oder den Parameter weglassen."
        )


class GapOptionPricerTests(unittest.TestCase):
    def test_norm_cdf_zero(self) -> None:
        self.assertAlmostEqual(norm_cdf(0.0), 0.5, places=12)

    def test_t_zero_returns_exact_payoff(self) -> None:
        call_price = price_gap_analytic(
            S0=105.0,
            k_payoff=100.0,
            k_trigger=102.0,
            T=0.0,
            r=0.03,
            q=0.01,
            sigma=0.2,
            option_type="call",
        )
        put_price = price_gap_crr(
            S0=95.0,
            k_payoff=100.0,
            k_trigger=98.0,
            T=0.0,
            r=0.03,
            q=0.01,
            sigma=0.2,
            option_type="put",
            steps=100,
        )

        self.assertEqual(call_price, 5.0)
        self.assertEqual(put_price, 5.0)

    def test_analytic_and_crr_gap_call_are_close(self) -> None:
        analytic = price_gap_analytic(
            S0=100.0,
            k_payoff=97.0,
            k_trigger=100.0,
            T=1.0,
            r=0.03,
            q=0.01,
            sigma=0.2,
            option_type="call",
        )
        crr = price_gap_crr(
            S0=100.0,
            k_payoff=97.0,
            k_trigger=100.0,
            T=1.0,
            r=0.03,
            q=0.01,
            sigma=0.2,
            option_type="call",
            steps=10_000,
        )

        self.assertAlmostEqual(analytic, crr, delta=0.08)

    def test_analytic_and_crr_gap_put_are_close(self) -> None:
        analytic = price_gap_analytic(
            S0=100.0,
            k_payoff=103.0,
            k_trigger=100.0,
            T=1.0,
            r=0.03,
            q=0.01,
            sigma=0.2,
            option_type="put",
        )
        crr = price_gap_crr(
            S0=100.0,
            k_payoff=103.0,
            k_trigger=100.0,
            T=1.0,
            r=0.03,
            q=0.01,
            sigma=0.2,
            option_type="put",
            steps=10_000,
        )

        self.assertAlmostEqual(analytic, crr, delta=0.08)

    def test_historical_volatility_positive_for_non_constant_prices(self) -> None:
        prices = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=6, freq="D"),
                "close": [100.0, 101.0, 99.5, 102.0, 101.5, 103.0],
            }
        )

        sigma = estimate_historical_volatility(
            prices=prices,
            lookback_days=5,
            annualization=252,
        )

        self.assertGreater(sigma, 0.0)

    def test_daily_event_gap_payoff_uses_first_trigger_after_sale(self) -> None:
        closes = np.array([100.0, 86.0, 70.0], dtype=float)

        result = _daily_event_gap_payoff_from_closes(
            closes=closes,
            start_idx=0,
            maturity_days=2,
            gap_threshold=-0.15,
        )

        self.assertTrue(result["event"])
        self.assertEqual(result["event_idx"], 2)
        self.assertAlmostEqual(result["payoff"], 16.0)

    def test_window_event_gap_payoff_uses_first_three_day_trigger(self) -> None:
        closes = np.array([100.0, 98.0, 97.0, 94.0, 87.0], dtype=float)

        result = _window_event_gap_payoff_from_closes(
            closes=closes,
            start_idx=0,
            maturity_days=4,
            gap_threshold=-0.10,
            gap_window_days=3,
        )

        self.assertTrue(result["event"])
        self.assertEqual(result["event_window_start_idx"], 1)
        self.assertEqual(result["event_idx"], 4)
        self.assertAlmostEqual(result["event_return"], 87.0 / 98.0 - 1.0)
        self.assertAlmostEqual(result["payoff"], 11.0)

    def test_historical_gap_threshold_uses_loss_quantile(self) -> None:
        prices = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=5, freq="D"),
                "close": [100.0, 90.0, 85.5, 85.5, 89.775],
            }
        )
        returns = prices["close"].to_numpy(dtype=float)[1:] / prices["close"].to_numpy(dtype=float)[:-1] - 1.0
        expected = -float(np.quantile(-returns, 0.95))

        threshold = estimate_historical_gap_threshold(
            prices,
            gap_loss_quantile=0.95,
            gap_window_days=1,
        )

        self.assertAlmostEqual(threshold, expected)
        self.assertLess(threshold, 0.0)

    def test_historical_gap_threshold_uses_window_returns(self) -> None:
        prices = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=6, freq="D"),
                "close": [100.0, 99.0, 96.0, 90.0, 95.0, 86.0],
            }
        )
        closes = prices["close"].to_numpy(dtype=float)
        returns = closes[3:] / closes[:-3] - 1.0
        expected = -float(np.quantile(-returns, 0.95))

        threshold = estimate_historical_gap_threshold(
            prices,
            gap_loss_quantile=0.95,
            gap_window_days=3,
        )

        self.assertAlmostEqual(threshold, expected)
        self.assertLess(threshold, 0.0)

    def test_resolve_gap_threshold_supports_fixed_mode(self) -> None:
        prices = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=3, freq="D"),
                "close": [100.0, 99.0, 98.0],
            }
        )
        args = argparse.Namespace(gap_threshold_mode="fixed", gap_threshold=-0.15)

        self.assertAlmostEqual(resolve_gap_threshold(args, prices), -0.15)

    def test_btc_quantity_for_usdt_notional(self) -> None:
        self.assertAlmostEqual(
            btc_quantity_for_usdt_notional(S0=100_000.0, notional_usdt=1_000_000.0),
            10.0,
        )

    def test_daily_return_model_one_day_matches_gap_formula(self) -> None:
        S0 = 100.0
        gap_threshold = -0.15
        sigma = 0.4
        annualization = 365
        one_day_T = 1.0 / annualization
        direct = price_gap_analytic(
            S0=S0,
            k_payoff=S0,
            k_trigger=S0 * (1.0 + gap_threshold),
            T=one_day_T,
            r=0.0,
            q=0.0,
            sigma=sigma,
            option_type="put",
        )

        estimated = price_daily_return_gap_put_analytic(
            S0=S0,
            gap_threshold=gap_threshold,
            maturity_days=1,
            r=0.0,
            q=0.0,
            sigma=sigma,
            annualization=annualization,
        )

        self.assertAlmostEqual(float(estimated["premium"]), direct)
        self.assertAlmostEqual(float(estimated["first_trigger_multiplier"]), 1.0)

    def test_window_return_model_single_window_matches_gap_formula(self) -> None:
        S0 = 100.0
        gap_threshold = -0.10
        sigma = 0.4
        annualization = 365
        window_T = 3.0 / annualization
        direct = price_gap_analytic(
            S0=S0,
            k_payoff=S0,
            k_trigger=S0 * (1.0 + gap_threshold),
            T=window_T,
            r=0.0,
            q=0.0,
            sigma=sigma,
            option_type="put",
        )

        estimated = price_window_return_gap_put_analytic(
            S0=S0,
            gap_threshold=gap_threshold,
            maturity_days=3,
            gap_window_days=3,
            r=0.0,
            q=0.0,
            sigma=sigma,
            annualization=annualization,
        )

        self.assertAlmostEqual(float(estimated["premium"]), direct)
        self.assertEqual(estimated["trigger_windows"], 1)
        self.assertAlmostEqual(float(estimated["first_trigger_multiplier"]), 1.0)

    def test_daily_return_model_uses_week_as_repeated_one_day_triggers(self) -> None:
        one_day = price_daily_return_gap_put_analytic(
            S0=100.0,
            gap_threshold=-0.05,
            maturity_days=1,
            r=0.0,
            q=0.0,
            sigma=0.8,
            annualization=365,
        )
        weekly = price_daily_return_gap_put_analytic(
            S0=100.0,
            gap_threshold=-0.05,
            maturity_days=7,
            r=0.0,
            q=0.0,
            sigma=0.8,
            annualization=365,
        )

        self.assertGreater(float(weekly["premium"]), float(one_day["premium"]))
        self.assertLessEqual(float(weekly["first_trigger_multiplier"]), 7.0)

    def test_window_return_model_uses_week_as_repeated_three_day_windows(self) -> None:
        single_window = price_window_return_gap_put_analytic(
            S0=100.0,
            gap_threshold=-0.10,
            maturity_days=3,
            gap_window_days=3,
            r=0.0,
            q=0.0,
            sigma=0.8,
            annualization=365,
        )
        weekly = price_window_return_gap_put_analytic(
            S0=100.0,
            gap_threshold=-0.10,
            maturity_days=7,
            gap_window_days=3,
            r=0.0,
            q=0.0,
            sigma=0.8,
            annualization=365,
        )

        self.assertEqual(weekly["trigger_windows"], 5)
        self.assertGreater(float(weekly["premium"]), float(single_window["premium"]))
        self.assertLessEqual(float(weekly["first_trigger_multiplier"]), 5.0)

    def test_empirical_gap_premium_scales_historical_payoff_to_current_spot(self) -> None:
        prices = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=4, freq="D"),
                "close": [100.0, 80.0, 80.0, 80.0],
            }
        )

        premium = estimate_empirical_gap_premium(
            calibration_prices=prices,
            S0=200.0,
            gap_threshold=-0.15,
            maturity_days=1,
            r=0.0,
            T=1.0 / 365.0,
            payoff_mode="daily-event",
        )

        self.assertAlmostEqual(premium, 200.0 * ((20.0 / 100.0) / 3.0))

    def test_empirical_terminal_gap_premium_uses_scaled_historical_windows(self) -> None:
        prices = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=4, freq="D"),
                "close": [100.0, 80.0, 100.0, 70.0],
            }
        )

        estimate = estimate_empirical_terminal_gap_premium(
            calibration_prices=prices,
            S0=100.0,
            k_payoff=100.0,
            k_trigger=90.0,
            maturity_days=1,
            r=0.0,
            T=1.0 / 365.0,
            option_type="put",
        )

        self.assertEqual(estimate["calibration_windows"], 3)
        self.assertEqual(estimate["event_count"], 2)
        self.assertAlmostEqual(estimate["event_probability"], 2.0 / 3.0)
        self.assertAlmostEqual(estimate["premium"], 100.0 * ((0.2 + 0.0 + 0.3) / 3.0))

    def test_load_daily_closes_from_sqlite_aggregates_hourly_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "ohlcv.sqlite"
            rows = []
            base = pd.Timestamp("2024-01-01", tz="UTC")

            for day in range(2):
                for hour in range(24):
                    timestamp = base + pd.Timedelta(days=day, hours=hour)
                    open_time = int(timestamp.timestamp() * 1000)
                    close_time = int((timestamp + pd.Timedelta(hours=1)).timestamp() * 1000) - 1
                    close = 100.0 + day * 10.0 + hour
                    rows.append(("BTCUSDT", "1h", open_time, close, close, close, close, 1.0, close_time))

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
                        volume REAL,
                        close_time INTEGER NOT NULL
                    )
                    """
                )
                conn.executemany(
                    """
                    INSERT INTO ohlcv
                    (symbol, interval, open_time, open, high, low, close, volume, close_time)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                conn.commit()
            finally:
                conn.close()

            daily = load_daily_closes_from_sqlite(
                db_path=str(db_path),
                symbol="BTCUSDT",
                interval="1h",
                min_hours_per_day=20,
            )

            self.assertEqual(len(daily), 2)
            self.assertAlmostEqual(float(daily["close"].iloc[0]), 123.0)
            self.assertAlmostEqual(float(daily["close"].iloc[1]), 133.0)

    def test_missing_r_raises_clear_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            price_path = Path(tmp_dir) / "prices.csv"
            pd.DataFrame(
                {
                    "date": pd.date_range("2024-01-01", periods=40, freq="D"),
                    "close": [100.0 + idx * 0.2 for idx in range(40)],
                }
            ).to_csv(price_path, index=False)

            args = argparse.Namespace(
                prices=str(price_path),
                rates=None,
                dividends=None,
                r=None,
                q=0.0,
                k_payoff=100.0,
                k_trigger=100.0,
                maturity_days=30,
                option_type="put",
                lookback_days=5,
                annualization=252,
                steps=100,
                rate_mode="latest",
                out=None,
            )

            with self.assertRaisesRegex(ValueError, "Risikofreier Zinssatz fehlt"):
                run_pricing(args)


def run_tests() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GapOptionPricerTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.run_tests:
        raise SystemExit(run_tests())

    try:
        if args.backtest:
            results = run_backtest(args)
            print_backtest_summary(results)

            if args.out:
                trades_path, summary_path = write_backtest_csv(results, args.out)
                print()
                print(f"Backtest trades CSV: {trades_path}")
                print(f"Backtest summary CSV: {summary_path}")
        else:
            _require_pricing_args(args, parser)
            results = run_pricing(args)
            print_summary(results)

            if args.out:
                write_results_csv(results, args.out)

    except Exception as exc:
        print(f"Fehler: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()


# Beispielaufrufe:
#
# 1) Pricing mit lokaler SQLite-Datenbank, explizitem risikofreiem Zinssatz und q=0:
# python gap_option_pricer.py \
#   --r 0.035 \
#   --q 0.0 \
#   --gap-threshold-mode fixed \
#   --gap-threshold -0.10 \
#   --gap-window-days 2 \
#   --maturity-days 7
#
# 2) Pricing mit lokalem Zins-CSV und lokalem Dividendenrendite-CSV:
# python gap_option_pricer.py \
#   --prices prices.csv \
#   --rates rates.csv \
#   --dividends dividends.csv \
#   --gap-threshold-mode fixed \
#   --gap-threshold -0.10 \
#   --gap-window-days 2 \
#   --maturity-days 7 \
#   --rate-mode latest \
#   --steps 2000 \
#   --out result.csv
#
# 3) Pricing mit Durchschnitt der letzten lookback-days für r und q:
# python gap_option_pricer.py \
#   --prices prices.csv \
#   --rates rates.csv \
#   --dividends dividends.csv \
#   --gap-threshold-mode fixed \
#   --gap-threshold -0.10 \
#   --gap-window-days 2 \
#   --maturity-days 7 \
#   --lookback-days 252 \
#   --rate-mode average
#
# 4) Rollierender Wochen-Backtest mit der lokalen SQLite-Datenbank:
# python gap_option_pricer.py \
#   --backtest \
#   --r 0.0 \
#   --q 0.0 \
#   --gap-threshold-mode fixed \
#   --gap-threshold -0.10 \
#   --gap-window-days 2 \
#   --out outputs/backtest.csv
#
# 5) Unit-Tests ausführen:
# python gap_option_pricer.py --run-tests
