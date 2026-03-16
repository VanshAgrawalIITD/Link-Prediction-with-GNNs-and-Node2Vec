#!/usr/bin/env python3
"""Freeze stock universes with metadata and download raw daily OHLCV files."""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/symdir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/symdir/otherlisted.txt"
NSE_EQUITY_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
NSE_EQUITY_FALLBACK_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
NASDAQ_SCREENER_URL = (
    "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=12000&offset=0&download=true"
)
NIFTY500_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)


def progress(step: int, total: int, message: str) -> None:
    print(f"[{step}/{total}] {message}")


def normalize_symbol(value: object) -> str:
    return str(value).strip().upper()


def parse_market_cap(value: object) -> float:
    text = str(value).strip().replace(",", "")
    if text in ("", "None", "nan", "NaN"):
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def fetch_csv(url: str, sep: str = ",", retries: int = 3) -> pd.DataFrame:
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=40)
            resp.raise_for_status()
            return pd.read_csv(io.StringIO(resp.text), sep=sep)
        except Exception as exc:  # noqa: BLE001
            if attempt == retries:
                raise RuntimeError(f"Failed to fetch {url}: {exc}") from exc
            time.sleep(1.2 * attempt)
    raise RuntimeError(f"Failed to fetch {url}")


def fetch_nse_equity_list() -> pd.DataFrame:
    for url in (NSE_EQUITY_URL, NSE_EQUITY_FALLBACK_URL):
        try:
            return fetch_csv(url)
        except Exception:  # noqa: BLE001
            continue
    raise RuntimeError("Unable to fetch NSE equity list from primary/fallback URLs.")


def fetch_nasdaq_screener() -> pd.DataFrame:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.nasdaq.com/",
    }
    resp = requests.get(NASDAQ_SCREENER_URL, headers=headers, timeout=60)
    resp.raise_for_status()
    rows = resp.json().get("data", {}).get("rows", [])
    if not rows:
        raise RuntimeError("Nasdaq screener API returned no rows.")
    df = pd.DataFrame(rows)
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["marketCapNum"] = df["marketCap"].apply(parse_market_cap)
    return df


def clean_daily_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.reset_index()
    if "Date" not in out.columns:
        for col in out.columns:
            if str(col).lower() in ("datetime", "index"):
                out = out.rename(columns={col: "Date"})
                break
    if "Adj Close" not in out.columns and "Close" in out.columns:
        out["Adj Close"] = out["Close"]

    cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    available = [c for c in cols if c in out.columns]
    out = out[available]
    if "Date" not in out.columns or "Close" not in out.columns:
        return pd.DataFrame()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    if "Adj Close" not in out.columns:
        out["Adj Close"] = out["Close"]
    if "Volume" not in out.columns:
        out["Volume"] = 0
    return out[cols]


def symbol_to_yf(symbol: str, exchange: str) -> str:
    s = symbol.strip().upper()
    s = s.replace(".", "-").replace("/", "-")
    if exchange == "NSE" and not s.endswith(".NS"):
        s = f"{s}.NS"
    return s


def load_ticker_set(path: Path) -> set[str]:
    df = pd.read_csv(path)
    if "ticker" not in df.columns:
        raise ValueError(f"{path} missing 'ticker' column")
    return set(df["ticker"].astype(str).str.strip().str.upper())


def freeze_universes(args: argparse.Namespace, universe_dir: Path) -> dict[str, pd.DataFrame]:
    nasdaq_base = sorted(load_ticker_set(args.nasdaq_base))
    nyse_base = sorted(load_ticker_set(args.nyse_base))
    nse_base = sorted(load_ticker_set(args.nse_base))

    nasdaq_selected = load_ticker_set(args.nasdaq_selected)
    nyse_selected = load_ticker_set(args.nyse_selected)
    nse_selected = load_ticker_set(args.nse_selected)
    nasdaq_rule_name = args.nasdaq_selected.name
    nyse_rule_name = args.nyse_selected.name
    nse_rule_name = args.nse_selected.name

    nasdaq_master = fetch_csv(NASDAQ_LISTED_URL, sep="|")
    other_master = fetch_csv(OTHER_LISTED_URL, sep="|")
    nse_master = fetch_nse_equity_list()
    screener = fetch_nasdaq_screener()
    nifty500 = fetch_csv(NIFTY500_URL)

    nasdaq_master = nasdaq_master[
        nasdaq_master["Symbol"].astype(str).str.strip() != "File Creation Time"
    ].copy()
    other_master = other_master[
        other_master["ACT Symbol"].astype(str).str.strip() != "File Creation Time"
    ].copy()
    nyse_master = other_master[other_master["Exchange"].astype(str).str.upper() == "N"].copy()

    screener_meta = (
        screener[["symbol", "name", "sector", "industry"]]
        .drop_duplicates(subset=["symbol"])
        .rename(columns={"symbol": "ticker", "name": "company_name"})
    )

    nasdaq_master_meta = pd.DataFrame(
        {
            "ticker": nasdaq_master["Symbol"].astype(str).str.strip().str.upper(),
            "company_name": nasdaq_master.get("Security Name", "").astype(str).str.strip(),
        }
    ).drop_duplicates(subset=["ticker"])
    nasdaq_meta = pd.DataFrame({"ticker": nasdaq_base})
    nasdaq_meta = nasdaq_meta.merge(nasdaq_master_meta, on="ticker", how="left")
    nasdaq_meta["exchange"] = "NASDAQ"
    nasdaq_meta = nasdaq_meta.merge(screener_meta, on="ticker", how="left", suffixes=("", "_api"))
    nasdaq_meta["company_name"] = nasdaq_meta["company_name"].mask(
        nasdaq_meta["company_name"].eq(""), nasdaq_meta["company_name_api"]
    )
    nasdaq_meta["sector"] = nasdaq_meta["sector"].fillna("")
    nasdaq_meta["industry"] = nasdaq_meta["industry"].fillna("")
    nasdaq_meta["included"] = nasdaq_meta["ticker"].isin(nasdaq_selected)
    nasdaq_meta["reason"] = nasdaq_meta["included"].map({
        True: f"selected_by_file:{nasdaq_rule_name}",
        False: f"excluded_by_file:{nasdaq_rule_name}",
    })
    nasdaq_meta = nasdaq_meta[
        ["ticker", "company_name", "sector", "industry", "exchange", "included", "reason"]
    ].sort_values("ticker")

    nyse_master_meta = pd.DataFrame(
        {
            "ticker": nyse_master["ACT Symbol"].astype(str).str.strip().str.upper(),
            "company_name": nyse_master.get("Security Name", "").astype(str).str.strip(),
        }
    ).drop_duplicates(subset=["ticker"])
    nyse_meta = pd.DataFrame({"ticker": nyse_base})
    nyse_meta = nyse_meta.merge(nyse_master_meta, on="ticker", how="left")
    nyse_meta["exchange"] = "NYSE"
    nyse_meta = nyse_meta.merge(screener_meta, on="ticker", how="left", suffixes=("", "_api"))
    nyse_meta["company_name"] = nyse_meta["company_name"].mask(
        nyse_meta["company_name"].eq(""), nyse_meta["company_name_api"]
    )
    nyse_meta["sector"] = nyse_meta["sector"].fillna("")
    nyse_meta["industry"] = nyse_meta["industry"].fillna("")
    nyse_meta["included"] = nyse_meta["ticker"].isin(nyse_selected)
    nyse_meta["reason"] = nyse_meta["included"].map({
        True: f"selected_by_file:{nyse_rule_name}",
        False: f"excluded_by_file:{nyse_rule_name}",
    })
    nyse_meta = nyse_meta[
        ["ticker", "company_name", "sector", "industry", "exchange", "included", "reason"]
    ].sort_values("ticker")

    nifty_meta = nifty500[["Symbol", "Company Name", "Industry"]].rename(
        columns={"Symbol": "ticker", "Company Name": "nifty_company_name", "Industry": "nifty_industry"}
    )
    nifty_meta["ticker"] = nifty_meta["ticker"].astype(str).str.strip().str.upper()
    nifty_meta = nifty_meta.drop_duplicates(subset=["ticker"])

    nse_master_meta = pd.DataFrame(
        {
            "ticker": nse_master["SYMBOL"].astype(str).str.strip().str.upper(),
            "company_name": nse_master.get("NAME OF COMPANY", "").astype(str).str.strip(),
        }
    ).drop_duplicates(subset=["ticker"])
    nse_meta = pd.DataFrame({"ticker": nse_base})
    nse_meta = nse_meta.merge(nse_master_meta, on="ticker", how="left")
    nse_meta["exchange"] = "NSE"
    nse_meta = nse_meta.merge(nifty_meta, on="ticker", how="left")
    nse_meta["company_name"] = nse_meta["company_name"].mask(
        nse_meta["company_name"].eq(""), nse_meta["nifty_company_name"]
    )
    nse_meta["industry"] = nse_meta["nifty_industry"].fillna("")
    nse_meta["sector"] = nse_meta["industry"]
    nse_meta["included"] = nse_meta["ticker"].isin(nse_selected)
    nse_meta["reason"] = nse_meta["included"].map({
        True: f"selected_by_file:{nse_rule_name}",
        False: f"excluded_by_file:{nse_rule_name}",
    })
    nse_meta = nse_meta[
        ["ticker", "company_name", "sector", "industry", "exchange", "included", "reason"]
    ].sort_values("ticker")

    universe_dir.mkdir(parents=True, exist_ok=True)
    nasdaq_meta.to_csv(universe_dir / "nasdaq_universe_metadata.csv", index=False)
    nyse_meta.to_csv(universe_dir / "nyse_universe_metadata.csv", index=False)
    nse_meta.to_csv(universe_dir / "nse_universe_metadata.csv", index=False)
    combined = pd.concat([nasdaq_meta, nyse_meta, nse_meta], ignore_index=True)
    combined.to_csv(universe_dir / "universe_metadata_all.csv", index=False)

    summary = {
        "nasdaq_total": int(len(nasdaq_meta)),
        "nasdaq_included": int(nasdaq_meta["included"].sum()),
        "nyse_total": int(len(nyse_meta)),
        "nyse_included": int(nyse_meta["included"].sum()),
        "nse_total": int(len(nse_meta)),
        "nse_included": int(nse_meta["included"].sum()),
        "timestamp_utc": pd.Timestamp.utcnow().isoformat(),
    }
    (universe_dir / "freeze_summary.json").write_text(json.dumps(summary, indent=2))

    return {"NASDAQ": nasdaq_meta, "NYSE": nyse_meta, "NSE": nse_meta}


def extract_single_ticker_frame(
    raw_df: pd.DataFrame, yf_symbol: str, batch_size: int
) -> pd.DataFrame:
    if batch_size == 1 and not isinstance(raw_df.columns, pd.MultiIndex):
        return clean_daily_frame(raw_df)

    if not isinstance(raw_df.columns, pd.MultiIndex):
        return pd.DataFrame()

    # Default yfinance layout: columns levels are [Price, Ticker].
    if yf_symbol in raw_df.columns.get_level_values(-1):
        sub = raw_df.xs(yf_symbol, axis=1, level=-1, drop_level=True)
        return clean_daily_frame(sub)
    return pd.DataFrame()


def download_exchange_data(
    exchange: str,
    tickers: list[str],
    start: str,
    end: str,
    out_dir: Path,
    batch_size: int = 80,
    skip_existing: bool = True,
    batch_pause_seconds: float = 1.0,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    to_fetch: list[str] = []
    for ticker in tickers:
        out_file = out_dir / f"{ticker}.csv"
        if skip_existing and out_file.exists():
            rows.append(
                {
                    "exchange": exchange,
                    "ticker": ticker,
                    "status": "skip_existing",
                    "rows": 0,
                    "error": "",
                }
            )
        else:
            to_fetch.append(ticker)

    if not to_fetch:
        return pd.DataFrame(rows)

    total_batches = (len(to_fetch) + batch_size - 1) // batch_size
    for batch_idx in range(total_batches):
        batch = to_fetch[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        yf_batch = [symbol_to_yf(t, exchange) for t in batch]
        print(
            f"    -> {exchange} batch {batch_idx + 1}/{total_batches}: "
            f"{len(batch)} tickers"
        )
        try:
            raw = yf.download(
                yf_batch,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=True,
                group_by="column",
            )
        except Exception as exc:  # noqa: BLE001
            for t in batch:
                rows.append(
                    {
                        "exchange": exchange,
                        "ticker": t,
                        "status": "fail",
                        "rows": 0,
                        "error": f"download_exception:{exc}",
                    }
                )
            continue

        for original_ticker, yf_symbol in zip(batch, yf_batch):
            try:
                cleaned = extract_single_ticker_frame(raw, yf_symbol, len(batch))
                if cleaned.empty:
                    rows.append(
                        {
                            "exchange": exchange,
                            "ticker": original_ticker,
                            "status": "fail",
                            "rows": 0,
                            "error": "empty_or_missing_columns",
                        }
                    )
                    continue
                output_path = out_dir / f"{original_ticker}.csv"
                cleaned.to_csv(output_path, index=False)
                rows.append(
                    {
                        "exchange": exchange,
                        "ticker": original_ticker,
                        "status": "ok",
                        "rows": int(len(cleaned)),
                        "error": "",
                    }
                )
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    {
                        "exchange": exchange,
                        "ticker": original_ticker,
                        "status": "fail",
                        "rows": 0,
                        "error": f"postprocess_exception:{exc}",
                    }
                )

        if batch_pause_seconds > 0:
            time.sleep(batch_pause_seconds)

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze universes with metadata and download daily OHLCV raw files."
    )
    parser.add_argument(
        "--nasdaq-base",
        type=Path,
        default=Path("data/tickers/nasdaq_tickers.csv"),
        help="Canonical NASDAQ ticker universe file.",
    )
    parser.add_argument(
        "--nyse-base",
        type=Path,
        default=Path("data/tickers/nyse_tickers.csv"),
        help="Canonical NYSE ticker universe file.",
    )
    parser.add_argument(
        "--nse-base",
        type=Path,
        default=Path("data/tickers/nse_tickers_raw.csv"),
        help="Canonical NSE ticker universe file.",
    )
    parser.add_argument(
        "--nasdaq-selected",
        type=Path,
        default=Path("data/tickers/nasdaq_selected_all.csv"),
        help="Ticker CSV for included NASDAQ universe.",
    )
    parser.add_argument(
        "--nyse-selected",
        type=Path,
        default=Path("data/tickers/nyse_selected_all.csv"),
        help="Ticker CSV for included NYSE universe.",
    )
    parser.add_argument(
        "--nse-selected",
        type=Path,
        default=Path("data/tickers/nse_selected_all.csv"),
        help="Ticker CSV for included NSE universe.",
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--universe-dir", type=Path, default=Path("data/universe"))
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument(
        "--download-exchanges",
        type=str,
        default="NASDAQ,NYSE,NSE",
        help="Comma-separated exchanges to download (subset of NASDAQ,NYSE,NSE).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip downloading tickers whose raw CSV already exists.",
    )
    parser.add_argument(
        "--batch-pause-seconds",
        type=float,
        default=1.0,
        help="Pause between batches to reduce provider rate limits.",
    )
    parser.add_argument(
        "--freeze-only",
        action="store_true",
        help="Only freeze universe metadata; skip OHLCV downloads.",
    )
    args = parser.parse_args()
    selected_exchanges = {x.strip().upper() for x in args.download_exchanges.split(",") if x.strip()}

    total_steps = 6

    progress(1, total_steps, "Freezing universes and metadata")
    frozen = freeze_universes(args, args.universe_dir)
    print(
        "    -> Included counts: "
        f"NASDAQ={int(frozen['NASDAQ']['included'].sum())}, "
        f"NYSE={int(frozen['NYSE']['included'].sum())}, "
        f"NSE={int(frozen['NSE']['included'].sum())}"
    )

    if args.freeze_only:
        progress(2, total_steps, "Freeze-only mode: skipping downloads")
        progress(3, total_steps, "Freeze-only mode: skipping downloads")
        progress(4, total_steps, "Freeze-only mode: skipping downloads")
        progress(5, total_steps, "Freeze-only mode: no download logs written")
        progress(6, total_steps, "Completed")
        print(f"Universe metadata dir: {args.universe_dir.resolve()}")
        return

    nasdaq_log = pd.DataFrame(columns=["exchange", "ticker", "status", "rows", "error"])
    if "NASDAQ" in selected_exchanges:
        progress(2, total_steps, "Downloading NASDAQ OHLCV (2013-01-01 to 2018-01-01)")
        nasdaq_tickers = frozen["NASDAQ"].loc[frozen["NASDAQ"]["included"], "ticker"].tolist()
        nasdaq_log = download_exchange_data(
            "NASDAQ",
            nasdaq_tickers,
            "2013-01-01",
            "2018-01-01",
            args.raw_root / "nasdaq",
            args.batch_size,
            skip_existing=args.skip_existing,
            batch_pause_seconds=args.batch_pause_seconds,
        )
    else:
        progress(2, total_steps, "Skipping NASDAQ download (not selected)")

    nyse_log = pd.DataFrame(columns=["exchange", "ticker", "status", "rows", "error"])
    if "NYSE" in selected_exchanges:
        progress(3, total_steps, "Downloading NYSE OHLCV (2013-01-01 to 2018-01-01)")
        nyse_tickers = frozen["NYSE"].loc[frozen["NYSE"]["included"], "ticker"].tolist()
        nyse_log = download_exchange_data(
            "NYSE",
            nyse_tickers,
            "2013-01-01",
            "2018-01-01",
            args.raw_root / "nyse",
            args.batch_size,
            skip_existing=args.skip_existing,
            batch_pause_seconds=args.batch_pause_seconds,
        )
    else:
        progress(3, total_steps, "Skipping NYSE download (not selected)")

    nse_log = pd.DataFrame(columns=["exchange", "ticker", "status", "rows", "error"])
    if "NSE" in selected_exchanges:
        progress(4, total_steps, "Downloading NSE OHLCV (2020-01-01 to 2026-01-01)")
        nse_tickers = frozen["NSE"].loc[frozen["NSE"]["included"], "ticker"].tolist()
        nse_log = download_exchange_data(
            "NSE",
            nse_tickers,
            "2020-01-01",
            "2026-01-01",
            args.raw_root / "nse",
            args.batch_size,
            skip_existing=args.skip_existing,
            batch_pause_seconds=args.batch_pause_seconds,
        )
    else:
        progress(4, total_steps, "Skipping NSE download (not selected)")

    progress(5, total_steps, "Writing download logs")
    download_log = pd.concat([nasdaq_log, nyse_log, nse_log], ignore_index=True)
    log_path = args.raw_root / "download_log.csv"
    if log_path.exists():
        prev = pd.read_csv(log_path)
        download_log = pd.concat([prev, download_log], ignore_index=True)
        download_log = download_log.drop_duplicates(subset=["exchange", "ticker"], keep="last")
    download_log.to_csv(log_path, index=False)

    summary = (
        download_log.groupby(["exchange", "status"])["ticker"]
        .count()
        .rename("count")
        .reset_index()
        .sort_values(["exchange", "status"])
    )
    summary.to_csv(args.raw_root / "download_summary.csv", index=False)

    progress(6, total_steps, "Completed")
    print(summary.to_string(index=False))
    print(f"Universe metadata dir: {args.universe_dir.resolve()}")
    print(f"Raw data dir: {args.raw_root.resolve()}")


if __name__ == "__main__":
    main()
