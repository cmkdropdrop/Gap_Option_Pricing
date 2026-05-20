#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Download Binance OHLCV candles into a local SQLite database.

Default use case for this repo:
    python download_binance_ohlcv.py

This downloads BTCUSDT 4h spot klines for the last 10 years and stores them in
BTCUSDT_4h_ohlcv.sqlite. The table name and core columns match the loader in
gap_option_pricer.py.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable


BINANCE_SPOT_KLINES_URL = "https://api.binance.com/api/v3/klines"
DEFAULT_SYMBOL = "BTCUSDT"
DEFAULT_INTERVAL = "4h"
DEFAULT_YEARS = 10
DEFAULT_DB = "BTCUSDT_4h_ohlcv.sqlite"
DEFAULT_LIMIT = 1000

INTERVAL_TO_MILLISECONDS = {
    "1m": 60_000,
    "3m": 3 * 60_000,
    "5m": 5 * 60_000,
    "15m": 15 * 60_000,
    "30m": 30 * 60_000,
    "1h": 60 * 60_000,
    "2h": 2 * 60 * 60_000,
    "4h": 4 * 60 * 60_000,
    "6h": 6 * 60 * 60_000,
    "8h": 8 * 60 * 60_000,
    "12h": 12 * 60 * 60_000,
    "1d": 24 * 60 * 60_000,
    "3d": 3 * 24 * 60 * 60_000,
    "1w": 7 * 24 * 60 * 60_000,
}


def parse_utc_datetime(value: str) -> datetime:
    text = value.strip()
    if not text:
        raise argparse.ArgumentTypeError("Datum darf nicht leer sein.")

    if text.endswith("Z"):
        text = text[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Ungueltiges Datum {value!r}. Erwartet z.B. 2020-01-01 oder 2020-01-01T00:00:00Z."
        ) from exc

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)

    return parsed.astimezone(timezone.utc)


def to_milliseconds(value: datetime) -> int:
    return int(value.timestamp() * 1000)


def from_milliseconds(value: int) -> datetime:
    return datetime.fromtimestamp(value / 1000.0, tz=timezone.utc)


def ensure_ohlcv_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ohlcv (
            symbol TEXT NOT NULL,
            interval TEXT NOT NULL,
            open_time INTEGER NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL,
            close_time INTEGER NOT NULL,
            quote_asset_volume REAL,
            trades INTEGER,
            taker_buy_base_volume REAL,
            taker_buy_quote_volume REAL,
            PRIMARY KEY (symbol, interval, open_time)
        )
        """
    )
    existing_columns = {
        row[1] for row in conn.execute("PRAGMA table_info(ohlcv)").fetchall()
    }
    optional_columns = {
        "quote_asset_volume": "REAL",
        "trades": "INTEGER",
        "taker_buy_base_volume": "REAL",
        "taker_buy_quote_volume": "REAL",
    }
    for column, column_type in optional_columns.items():
        if column not in existing_columns:
            conn.execute(f"ALTER TABLE ohlcv ADD COLUMN {column} {column_type}")

    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_ohlcv_symbol_interval_open_time
        ON ohlcv(symbol, interval, open_time)
        """
    )
    conn.commit()


def fetch_klines(
    url: str,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    limit: int,
    retries: int,
) -> list[list[Any]]:
    params = urllib.parse.urlencode(
        {
            "symbol": symbol.upper(),
            "interval": interval,
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": limit,
        }
    )
    request_url = f"{url}?{params}"
    request = urllib.request.Request(
        request_url,
        headers={"User-Agent": "gap-option-pricing-ohlcv-downloader/1.0"},
    )

    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = response.read().decode("utf-8")
            data = json.loads(payload)
            if not isinstance(data, list):
                raise RuntimeError(f"Unerwartete Binance-Antwort: {data!r}")
            return data
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code in {418, 429} and attempt < retries:
                retry_after = int(exc.headers.get("Retry-After", "5"))
                time.sleep(max(retry_after, 5))
                continue
            raise RuntimeError(f"Binance HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(f"Binance-Request fehlgeschlagen: {exc}") from exc

    raise RuntimeError("Binance-Request fehlgeschlagen.")


def kline_to_row(symbol: str, interval: str, kline: list[Any]) -> tuple[Any, ...]:
    if len(kline) < 11:
        raise ValueError(f"Ungueltige Kline-Antwort mit {len(kline)} Feldern: {kline!r}")

    return (
        symbol.upper(),
        interval,
        int(kline[0]),
        float(kline[1]),
        float(kline[2]),
        float(kline[3]),
        float(kline[4]),
        float(kline[5]),
        int(kline[6]),
        float(kline[7]),
        int(kline[8]),
        float(kline[9]),
        float(kline[10]),
    )


def insert_rows(conn: sqlite3.Connection, rows: Iterable[tuple[Any, ...]]) -> int:
    row_list = list(rows)
    if not row_list:
        return 0

    conn.executemany(
        """
        INSERT OR REPLACE INTO ohlcv (
            symbol,
            interval,
            open_time,
            open,
            high,
            low,
            close,
            volume,
            close_time,
            quote_asset_volume,
            trades,
            taker_buy_base_volume,
            taker_buy_quote_volume
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        row_list,
    )
    conn.commit()
    return len(row_list)


def stored_range(conn: sqlite3.Connection, symbol: str, interval: str) -> tuple[int, int | None, int | None]:
    row = conn.execute(
        """
        SELECT COUNT(*), MIN(open_time), MAX(open_time)
        FROM ohlcv
        WHERE symbol = ? AND interval = ?
        """,
        (symbol.upper(), interval),
    ).fetchone()
    if row is None:
        return 0, None, None

    return int(row[0]), None if row[1] is None else int(row[1]), None if row[2] is None else int(row[2])


def download_ohlcv(args: argparse.Namespace) -> int:
    if args.interval not in INTERVAL_TO_MILLISECONDS:
        raise ValueError(
            f"Nicht unterstuetztes Intervall {args.interval!r}. "
            f"Unterstuetzt: {', '.join(sorted(INTERVAL_TO_MILLISECONDS))}"
        )

    if args.limit <= 0 or args.limit > 1000:
        raise ValueError("--limit muss zwischen 1 und 1000 liegen.")

    now = datetime.now(timezone.utc)
    start_dt = args.start or (now - timedelta(days=365 * int(args.years)))
    end_dt = args.end or now
    if start_dt >= end_dt:
        raise ValueError("Startzeit muss vor Endzeit liegen.")

    start_ms = to_milliseconds(start_dt)
    end_ms = to_milliseconds(end_dt)
    interval_ms = INTERVAL_TO_MILLISECONDS[args.interval]

    db_path = Path(args.db)
    if db_path.parent and str(db_path.parent) != ".":
        db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    total_inserted = 0
    batches = 0
    current_start = start_ms

    stored_count = 0
    stored_min: int | None = None
    stored_max: int | None = None

    try:
        ensure_ohlcv_table(conn)

        while current_start <= end_ms:
            klines = fetch_klines(
                url=args.base_url,
                symbol=args.symbol,
                interval=args.interval,
                start_ms=current_start,
                end_ms=end_ms,
                limit=args.limit,
                retries=args.retries,
            )

            if not klines:
                break

            rows = [kline_to_row(args.symbol, args.interval, kline) for kline in klines]
            inserted = insert_rows(conn, rows)
            total_inserted += inserted
            batches += 1

            first_open = int(rows[0][2])
            last_open = int(rows[-1][2])
            print(
                f"Batch {batches}: {inserted} Kerzen "
                f"{from_milliseconds(first_open).isoformat()} bis "
                f"{from_milliseconds(last_open).isoformat()}"
            )

            next_start = last_open + interval_ms
            if next_start <= current_start:
                raise RuntimeError("Binance Pagination kam nicht voran; Abbruch zur Sicherheit.")

            current_start = next_start
            if len(klines) < args.limit:
                break

            time.sleep(float(args.sleep_seconds))

        stored_count, stored_min, stored_max = stored_range(conn, args.symbol, args.interval)
    finally:
        conn.close()

    print()
    print(f"SQLite DB: {db_path}")
    print(f"Symbol/Intervall: {args.symbol.upper()} {args.interval}")
    print(f"Zeitraum: {start_dt.isoformat()} bis {end_dt.isoformat()}")
    print(f"Geschriebene/aktualisierte Kerzen: {total_inserted}")
    if stored_min is not None and stored_max is not None:
        print(
            f"In DB gespeichert: {stored_count} Kerzen "
            f"{from_milliseconds(stored_min).isoformat()} bis "
            f"{from_milliseconds(stored_max).isoformat()}"
        )

    return total_inserted


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Laedt Binance Spot OHLCV-Kerzen und speichert sie in SQLite."
    )
    parser.add_argument("--symbol", default=DEFAULT_SYMBOL, help="Binance-Symbol. Default: BTCUSDT.")
    parser.add_argument("--interval", default=DEFAULT_INTERVAL, help="Binance-Kline-Intervall. Default: 4h.")
    parser.add_argument("--years", type=int, default=DEFAULT_YEARS, help="Rueckblick in Jahren. Default: 10.")
    parser.add_argument("--start", type=parse_utc_datetime, help="Optionaler UTC-Start, z.B. 2017-08-17.")
    parser.add_argument("--end", type=parse_utc_datetime, help="Optionales UTC-Ende, z.B. 2026-05-20T00:00:00Z.")
    parser.add_argument("--db", default=DEFAULT_DB, help=f"SQLite-Ausgabedatei. Default: {DEFAULT_DB}.")
    parser.add_argument("--base-url", default=BINANCE_SPOT_KLINES_URL, help="Binance Klines API URL.")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="API-Limit pro Request, max. 1000.")
    parser.add_argument("--retries", type=int, default=5, help="Retries fuer Netzwerk- und Rate-Limit-Fehler.")
    parser.add_argument("--sleep-seconds", type=float, default=0.2, help="Pause zwischen Requests.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    try:
        download_ohlcv(args)
    except Exception as exc:
        print(f"Fehler: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
