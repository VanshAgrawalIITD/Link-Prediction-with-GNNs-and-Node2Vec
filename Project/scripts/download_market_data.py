#!/usr/bin/env python3
"""Download daily OHLCV history for US and NSE tickers via yfinance."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import pandas as pd
import yfinance as yf


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance output to [Date, Open, High, Low, Close, Adj Close, Volume]."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [" ".join([str(x) for x in tup if str(x) != ""]).strip() for tup in out.columns]
        rename_map = {}
        for col in out.columns:
            low = col.lower()
            if "adj close" in low:
                rename_map[col] = "Adj Close"
            elif low.startswith("open"):
                rename_map[col] = "Open"
            elif low.startswith("high"):
                rename_map[col] = "High"
            elif low.startswith("low"):
                rename_map[col] = "Low"
            elif low.startswith("close"):
                rename_map[col] = "Close"
            elif low.startswith("volume"):
                rename_map[col] = "Volume"
        out = out.rename(columns=rename_map)

    out = out.reset_index()
    if "Date" not in out.columns:
        for col in out.columns:
            if str(col).lower() in ("datetime", "index"):
                out = out.rename(columns={col: "Date"})
                break

    expected = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    keep = [c for c in expected if c in out.columns]
    out = out[keep]

    if "Date" not in out.columns:
        return pd.DataFrame()

    out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%Y-%m-%d")
    if "Close" in out.columns:
        out = out.dropna(subset=["Close"])

    out = out.sort_values("Date").reset_index(drop=True)
    return out


def download_ticker(
    ticker: str,
    start: str,
    end: str,
    out_path: Path,
    max_retries: int = 3,
) -> tuple[bool, str]:
    for attempt in range(1, max_retries + 1):
        try:
            df = yf.download(
                ticker,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            df = clean_ohlcv(df)
            if df.empty:
                return False, "empty"

            df.to_csv(out_path, index=False)
            return True, "ok"
        except Exception as exc:  # noqa: BLE001
            if attempt == max_retries:
                return False, f"error:{exc}"
            time.sleep(1.0 * attempt)

    return False, "unknown"


def load_tickers(csv_path: Path) -> list[str]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Ticker file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if "ticker" not in df.columns:
        raise ValueError(f"Ticker file missing 'ticker' column: {csv_path}")
    tickers = df["ticker"].dropna().astype(str).str.strip().str.upper()
    tickers = tickers[tickers != ""]
    return sorted(tickers.unique().tolist())


def bulk_download(
    tickers: list[str],
    start: str,
    end: str,
    out_dir: Path,
    add_ns_suffix: bool = False,
    sleep_min: float = 0.2,
    sleep_max: float = 0.8,
    overwrite: bool = False,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, str, str]] = []

    for raw_ticker in tickers:
        ticker = raw_ticker.strip().upper()
        if add_ns_suffix and not ticker.endswith(".NS"):
            ticker = f"{ticker}.NS"

        out_file = out_dir / f"{ticker.replace('^', '')}.csv"
        if out_file.exists() and not overwrite:
            print(f"[SKIP] {ticker} already exists")
            rows.append((ticker, "skip", "exists"))
            continue

        ok, msg = download_ticker(ticker, start, end, out_file)
        if ok:
            print(f"[OK]   {ticker}")
            rows.append((ticker, "ok", msg))
        else:
            print(f"[FAIL] {ticker} ({msg})")
            rows.append((ticker, "fail", msg))

        time.sleep(random.uniform(sleep_min, sleep_max))

    return pd.DataFrame(rows, columns=["ticker", "status", "detail"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Download US and NSE stock datasets via yfinance.")
    parser.add_argument("--tickers-dir", type=Path, default=Path("."), help="Directory holding ticker CSVs.")
    parser.add_argument("--out-dir", type=Path, default=Path("stock_data"), help="Output root directory.")

    parser.add_argument("--us-start", type=str, default="2013-01-01")
    parser.add_argument("--us-end", type=str, default="2018-01-01")
    parser.add_argument("--nse-start", type=str, default="2020-01-01")
    parser.add_argument("--nse-end", type=str, default="2026-01-01")

    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing per-ticker CSVs.")
    args = parser.parse_args()

    us_out = args.out_dir / "US_2013_2017"
    nse_out = args.out_dir / "NSE_2020_2025"
    us_out.mkdir(parents=True, exist_ok=True)
    nse_out.mkdir(parents=True, exist_ok=True)

    nasdaq_tickers = load_tickers(args.tickers_dir / "nasdaq_tickers.csv")
    nyse_tickers = load_tickers(args.tickers_dir / "nyse_tickers.csv")
    nse_tickers = load_tickers(args.tickers_dir / "nse_tickers_raw.csv")

    us_tickers = sorted(set(nasdaq_tickers + nyse_tickers))
    print(f"US ticker count (deduped): {len(us_tickers)}")
    print(f"NSE ticker count: {len(nse_tickers)}")

    print("\nDownloading US (NASDAQ+NYSE) ...")
    us_log = bulk_download(
        us_tickers,
        start=args.us_start,
        end=args.us_end,
        out_dir=us_out,
        add_ns_suffix=False,
        overwrite=args.overwrite,
    )
    us_log.to_csv(args.out_dir / "us_download_log.csv", index=False)

    print("\nDownloading NSE India ...")
    nse_log = bulk_download(
        nse_tickers,
        start=args.nse_start,
        end=args.nse_end,
        out_dir=nse_out,
        add_ns_suffix=True,
        overwrite=args.overwrite,
    )
    nse_log.to_csv(args.out_dir / "nse_download_log.csv", index=False)

    print("\nDone.")
    print(f"US success: {(us_log['status'] == 'ok').sum()} / {len(us_log)}")
    print(f"NSE success: {(nse_log['status'] == 'ok').sum()} / {len(nse_log)}")


if __name__ == "__main__":
    main()

