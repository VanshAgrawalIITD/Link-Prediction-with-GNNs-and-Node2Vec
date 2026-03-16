#!/usr/bin/env python3
"""Collect current NIFTY 500 NSE history and derive the requested daily features."""

from __future__ import annotations

import argparse
import io
import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

DEFAULT_NIFTY500_URLS = [
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
]

NSE_EQUITY_URLS = [
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
]

OUTPUT_COLUMNS = [
    "date",
    "symbol",
    "open",
    "close",
    "close_adj",
    "ma_5",
    "ma_10",
    "ma_20",
    "ma_30",
    "trend_feature_5",
]

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"


def progress(step: int, total: int, message: str) -> None:
    print(f"[{step}/{total}] {message}")


def normalize_symbol(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


def fetch_csv_from_urls(urls: list[str], expected_col: str) -> tuple[pd.DataFrame, str]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        )
    }
    errors: list[str] = []
    for url in urls:
        for attempt in range(1, 4):
            try:
                resp = requests.get(url, headers=headers, timeout=30)
                resp.raise_for_status()
                df = pd.read_csv(io.StringIO(resp.text))
                if expected_col not in df.columns:
                    raise ValueError(f"Missing expected column {expected_col!r}")
                return df, url
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{url} attempt {attempt}: {exc}")
                time.sleep(1.5 * attempt)
    raise RuntimeError("Failed to fetch required CSV.\n" + "\n".join(errors))


def constituent_symbols(source_urls: list[str]) -> tuple[list[str], str]:
    df, source_url = fetch_csv_from_urls(source_urls, "Symbol")
    symbols = sorted(set(normalize_symbol(df["Symbol"]).tolist()))
    return symbols, source_url


def nse_equity_symbols() -> tuple[set[str], str]:
    df, source_url = fetch_csv_from_urls(NSE_EQUITY_URLS, "SYMBOL")
    if "SERIES" in df.columns:
        df = df[df["SERIES"].astype(str).str.upper() == "EQ"].copy()
    symbols = set(normalize_symbol(df["SYMBOL"]).tolist())
    return symbols, source_url


def fetch_yahoo_adj_close(symbol: str, start: str, end_exclusive: str, max_retries: int = 3) -> pd.DataFrame:
    yahoo_ticker = f"{symbol}.NS"
    period1 = int(datetime.fromisoformat(start).timestamp())
    period2 = int(datetime.fromisoformat(end_exclusive).timestamp())
    headers = {"User-Agent": "Mozilla/5.0"}
    params = {
        "period1": period1,
        "period2": period2,
        "interval": "1d",
        "includeAdjustedClose": "true",
        "events": "div,splits",
    }

    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(
                YAHOO_CHART_URL.format(ticker=yahoo_ticker),
                params=params,
                headers=headers,
                timeout=30,
            )
            resp.raise_for_status()
            payload = resp.json()
            result = (payload.get("chart", {}) or {}).get("result") or []
            if not result:
                return pd.DataFrame()
            result0 = result[0]
            timestamps = result0.get("timestamp") or []
            indicators = result0.get("indicators", {}) or {}
            quote_list = indicators.get("quote") or []
            adjclose_list = indicators.get("adjclose") or []
            if not quote_list:
                return pd.DataFrame()
            quote0 = quote_list[0] or {}
            if not adjclose_list:
                return pd.DataFrame()
            adjclose = adjclose_list[0].get("adjclose") or []
            opens = quote0.get("open") or []
            closes = quote0.get("close") or []
            if not timestamps or not adjclose or not opens or not closes:
                return pd.DataFrame()

            out = pd.DataFrame(
                {
                    "date": pd.to_datetime(timestamps, unit="s").strftime("%Y-%m-%d"),
                    "open": pd.to_numeric(pd.Series(opens), errors="coerce"),
                    "close": pd.to_numeric(pd.Series(closes), errors="coerce"),
                    "close_adj": pd.to_numeric(pd.Series(adjclose), errors="coerce"),
                }
            )
            out = out.dropna(subset=["open", "close", "close_adj"]).drop_duplicates(subset=["date"]).sort_values("date")
            return out.reset_index(drop=True)
        except Exception:  # noqa: BLE001
            if attempt == max_retries:
                return pd.DataFrame()
            time.sleep(1.5 * attempt)
    return pd.DataFrame()


def compute_features(price_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    out = price_df.copy()
    out["symbol"] = symbol
    out["ma_5"] = out["close_adj"].rolling(5, min_periods=5).mean()
    out["ma_10"] = out["close_adj"].rolling(10, min_periods=10).mean()
    out["ma_20"] = out["close_adj"].rolling(20, min_periods=20).mean()
    out["ma_30"] = out["close_adj"].rolling(30, min_periods=30).mean()
    out["trend_feature_5"] = out["close_adj"]
    return out[OUTPUT_COLUMNS]


def download_history(
    symbols: list[str],
    start: str,
    end_exclusive: str,
    sleep_seconds: float,
    universe_label: str,
) -> tuple[list[pd.DataFrame], list[dict[str, str]], list[dict[str, str]]]:
    all_frames: list[pd.DataFrame] = []
    source_rows: list[dict[str, str]] = []
    failure_rows: list[dict[str, str]] = []
    yahoo_link_template = "https://finance.yahoo.com/quote/{ticker}.NS/history/"

    for idx, symbol in enumerate(symbols, start=1):
        print(f"    -> {idx}/{len(symbols)} {symbol}")
        price_df = fetch_yahoo_adj_close(symbol, start=start, end_exclusive=end_exclusive)
        source_url = yahoo_link_template.format(ticker=symbol)
        if price_df.empty:
            failure_rows.append(
                {
                    "symbol": symbol,
                    "yahoo_ticker": f"{symbol}.NS",
                    "status": "fail",
                    "detail": "missing_or_empty_adj_close_history",
                    "source_url": source_url,
                }
            )
            source_rows.append(
                {
                    "symbol": symbol,
                    "constituent_universe": universe_label,
                    "price_source": "Yahoo Finance",
                    "source_url": source_url,
                    "status": "fail",
                }
            )
            time.sleep(sleep_seconds)
            continue

        feature_df = compute_features(price_df, symbol)
        all_frames.append(feature_df)
        source_rows.append(
            {
                "symbol": symbol,
                "constituent_universe": universe_label,
                "price_source": "Yahoo Finance",
                "source_url": source_url,
                "status": "ok",
            }
        )
        time.sleep(sleep_seconds)
    return all_frames, source_rows, failure_rows


def pick_sample_rows(features: pd.DataFrame, sample_symbols: list[str], rows_per_symbol: int = 5) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for symbol in sample_symbols:
        sdf = features[features["symbol"] == symbol].head(rows_per_symbol)
        if not sdf.empty:
            parts.append(sdf)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=OUTPUT_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect current NIFTY 500 adjusted-close features.")
    parser.add_argument("--start", type=str, default="2019-01-01")
    parser.add_argument("--end", type=str, default=str(date.today()))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/nifty500_current_features"),
        help="Directory for dataset and manifests.",
    )
    parser.add_argument(
        "--constituents-url",
        action="append",
        default=[],
        help="Explicit constituent CSV URL(s). If omitted, current NIFTY 500 URLs are used.",
    )
    parser.add_argument(
        "--universe-label",
        type=str,
        default="current_nifty_500_constituents",
        help="Universe label recorded in summary and source manifests.",
    )
    parser.add_argument(
        "--skip-nse-master-filter",
        action="store_true",
        help="Attempt all constituent symbols directly, even if absent from the current NSE EQ master.",
    )
    parser.add_argument("--sleep-seconds", type=float, default=0.2)
    args = parser.parse_args()

    total_steps = 6
    progress(1, total_steps, "Fetching current NIFTY 500 constituents")
    constituent_urls = args.constituents_url or DEFAULT_NIFTY500_URLS
    nifty_symbols, nifty_url = constituent_symbols(constituent_urls)

    progress(2, total_steps, "Fetching NSE equity master for symbol validation")
    nse_symbols, nse_master_url = nse_equity_symbols()

    if args.skip_nse_master_filter:
        matched_symbols = nifty_symbols
        missing_symbols = sorted([symbol for symbol in nifty_symbols if symbol not in nse_symbols])
    else:
        matched_symbols = sorted([symbol for symbol in nifty_symbols if symbol in nse_symbols])
        missing_symbols = sorted([symbol for symbol in nifty_symbols if symbol not in nse_symbols])

    progress(3, total_steps, "Downloading Yahoo Finance adjusted-close history")
    end_exclusive = (datetime.fromisoformat(args.end).date() + timedelta(days=1)).isoformat()
    frames, source_rows, failure_rows = download_history(
        matched_symbols,
        start=args.start,
        end_exclusive=end_exclusive,
        sleep_seconds=args.sleep_seconds,
        universe_label=args.universe_label,
    )

    progress(4, total_steps, "Assembling feature table")
    features = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=OUTPUT_COLUMNS)
    if not features.empty:
        features = features.drop_duplicates(subset=["date", "symbol"]).sort_values(["symbol", "date"]).reset_index(drop=True)

    progress(5, total_steps, "Writing outputs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = args.output_dir / "nifty500_nse_daily_features_2019_to_latest.csv"
    features.to_csv(dataset_path, index=False)

    sources_df = pd.DataFrame(source_rows).sort_values(["status", "symbol"], ascending=[False, True])
    sources_df.to_csv(args.output_dir / "source_links_by_symbol.csv", index=False)

    missing_df = pd.DataFrame(
        {
            "symbol": missing_symbols,
            "detail": "present_in_constituent_csv_but_missing_from_current_nse_eq_master",
        }
    )
    missing_df.to_csv(args.output_dir / "symbols_missing_from_source.csv", index=False)

    failures_df = pd.DataFrame(failure_rows)
    failures_df.to_csv(args.output_dir / "download_failures.csv", index=False)

    ok_symbols = sorted(features["symbol"].unique().tolist()) if not features.empty else []
    sample_symbols = ok_symbols[:3]
    samples_df = pick_sample_rows(features, sample_symbols)
    samples_df.to_csv(args.output_dir / "sample_rows_3_symbols.csv", index=False)

    summary = {
        "universe_basis": args.universe_label,
        "survivorship_bias": True,
        "constituent_source_url": nifty_url,
        "nse_master_source_url": nse_master_url,
        "price_source": "Yahoo Finance chart API / history pages",
        "date_start": args.start,
        "date_end_inclusive": args.end,
        "matched_current_constituents": len(matched_symbols),
        "missing_from_nse_master": len(missing_symbols),
        "download_success_symbols": len(ok_symbols),
        "download_failure_symbols": int(len(failures_df)),
        "row_count": int(len(features)),
        "output_dataset": str(dataset_path.resolve()),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    progress(6, total_steps, "Completed")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
