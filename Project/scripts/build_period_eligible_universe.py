#!/usr/bin/env python3
"""Build period-eligible (non-market-cap-filtered) ticker universes."""

from __future__ import annotations

import argparse
import io
import re
from pathlib import Path

import pandas as pd
import requests

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/symdir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/symdir/otherlisted.txt"
NSE_EQUITY_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
NSE_EQUITY_FALLBACK_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
NASDAQ_SCREENER_URL = (
    "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=12000&offset=0&download=true"
)

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)

NON_COMMON_SECURITY_KEYWORDS = [
    "warrant",
    "rights",
    "unit",
    "preferred",
    "depositary",
    "etf",
    "etn",
    "trust",
    "note",
    "bond",
    "debenture",
]


def progress(step: int, total: int, message: str) -> None:
    print(f"[{step}/{total}] {message}")


def fetch_text_csv(url: str, sep: str = ",") -> pd.DataFrame:
    headers = {"User-Agent": USER_AGENT}
    resp = requests.get(url, headers=headers, timeout=45)
    resp.raise_for_status()
    return pd.read_csv(io.StringIO(resp.text), sep=sep)


def fetch_nse_equity() -> pd.DataFrame:
    for url in (NSE_EQUITY_URL, NSE_EQUITY_FALLBACK_URL):
        try:
            return fetch_text_csv(url)
        except Exception:  # noqa: BLE001
            continue
    raise RuntimeError("Failed to fetch NSE equity list from primary and fallback URLs.")


def fetch_screener() -> pd.DataFrame:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.nasdaq.com/",
    }
    resp = requests.get(NASDAQ_SCREENER_URL, headers=headers, timeout=60)
    resp.raise_for_status()
    rows = resp.json().get("data", {}).get("rows", [])
    if not rows:
        raise RuntimeError("NASDAQ screener API returned empty rows.")
    df = pd.DataFrame(rows)
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["ipoyear_num"] = pd.to_numeric(df["ipoyear"], errors="coerce")
    return df


def normalize_ticker_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "ticker" not in df.columns:
        raise ValueError(f"Missing ticker column in {path}")
    out = pd.DataFrame({"ticker": df["ticker"].astype(str).str.strip().str.upper()})
    out = out[out["ticker"] != ""].drop_duplicates(subset=["ticker"]).reset_index(drop=True)
    return out


def has_non_common_name(security_name: str) -> bool:
    s = str(security_name).strip().lower()
    return any(k in s for k in NON_COMMON_SECURITY_KEYWORDS)


def build_us_eligible(
    base_tickers: pd.DataFrame,
    listing_meta: pd.DataFrame,
    screener: pd.DataFrame,
    cutoff_ipo_year: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # listing_meta requires columns: ticker, security_name
    meta = base_tickers.merge(listing_meta, on="ticker", how="left")
    meta = meta.merge(
        screener[["symbol", "ipoyear_num"]].rename(columns={"symbol": "ticker"}),
        on="ticker",
        how="left",
    )

    keep_pattern = ~meta["ticker"].str.contains(r"[\^\$]", regex=True)
    keep_name = ~meta["security_name"].apply(has_non_common_name)
    # keep ipo year if unknown, or if <= cutoff
    keep_ipo = meta["ipoyear_num"].isna() | (meta["ipoyear_num"] <= cutoff_ipo_year)

    meta["eligible"] = keep_pattern & keep_name & keep_ipo

    reasons = []
    for _, row in meta.iterrows():
        rs = []
        if not bool(keep_pattern.loc[_]):
            rs.append("ticker_pattern_non_common")
        if not bool(keep_name.loc[_]):
            rs.append("security_name_non_common")
        if not bool(keep_ipo.loc[_]):
            rs.append(f"ipo_after_{cutoff_ipo_year}")
        reasons.append("eligible" if not rs else ";".join(rs))
    meta["eligibility_reason"] = reasons

    selected = meta[meta["eligible"]][["ticker"]].drop_duplicates().sort_values("ticker")
    return selected, meta


def build_nse_eligible(base_tickers: pd.DataFrame, nse_master: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    master = nse_master.copy()
    master["ticker"] = master["SYMBOL"].astype(str).str.strip().str.upper()
    master["SERIES"] = master.get(" SERIES", master.get("SERIES", "")).astype(str).str.strip().str.upper()
    # handle either ' DATE OF LISTING' or 'DATE OF LISTING'
    date_col = None
    for c in master.columns:
        if c.strip().upper() == "DATE OF LISTING":
            date_col = c
            break
    if date_col is None:
        raise ValueError("NSE master missing DATE OF LISTING column")
    master["listing_date"] = pd.to_datetime(master[date_col].astype(str).str.strip(), format="%d-%b-%Y", errors="coerce")
    meta = base_tickers.merge(master[["ticker", "SERIES", "listing_date"]], on="ticker", how="left")

    keep_series = meta["SERIES"].fillna("").eq("EQ")
    keep_listing = meta["listing_date"].notna() & (meta["listing_date"] <= pd.Timestamp("2019-12-31"))
    meta["eligible"] = keep_series & keep_listing

    reasons = []
    for _, row in meta.iterrows():
        rs = []
        if not bool(keep_series.loc[_]):
            rs.append("series_not_EQ")
        if not bool(keep_listing.loc[_]):
            rs.append("listed_after_2019_or_missing_date")
        reasons.append("eligible" if not rs else ";".join(rs))
    meta["eligibility_reason"] = reasons

    selected = meta[meta["eligible"]][["ticker"]].drop_duplicates().sort_values("ticker")
    return selected, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build period-eligible universe files.")
    parser.add_argument("--tickers-dir", type=Path, default=Path("data/tickers"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/tickers"))
    parser.add_argument("--us-ipo-cutoff-year", type=int, default=2013)
    args = parser.parse_args()

    total = 8
    progress(1, total, "Loading local base ticker files")
    nasdaq_base = normalize_ticker_file(args.tickers_dir / "nasdaq_tickers.csv")
    nyse_base = normalize_ticker_file(args.tickers_dir / "nyse_tickers.csv")
    nse_base = normalize_ticker_file(args.tickers_dir / "nse_tickers_raw.csv")

    progress(2, total, "Fetching NASDAQ/NYSE listing metadata")
    nasdaq_listed = fetch_text_csv(NASDAQ_LISTED_URL, sep="|")
    nasdaq_listed = nasdaq_listed[nasdaq_listed["Symbol"].astype(str).str.strip() != "File Creation Time"]
    nasdaq_meta = pd.DataFrame(
        {
            "ticker": nasdaq_listed["Symbol"].astype(str).str.strip().str.upper(),
            "security_name": nasdaq_listed.get("Security Name", "").astype(str),
        }
    ).drop_duplicates(subset=["ticker"])

    other_listed = fetch_text_csv(OTHER_LISTED_URL, sep="|")
    other_listed = other_listed[other_listed["ACT Symbol"].astype(str).str.strip() != "File Creation Time"]
    nyse_listed = other_listed[other_listed["Exchange"].astype(str).str.upper() == "N"]
    nyse_meta = pd.DataFrame(
        {
            "ticker": nyse_listed["ACT Symbol"].astype(str).str.strip().str.upper(),
            "security_name": nyse_listed.get("Security Name", "").astype(str),
        }
    ).drop_duplicates(subset=["ticker"])

    progress(3, total, "Fetching screener IPO metadata")
    screener = fetch_screener()

    progress(4, total, "Building NASDAQ eligible universe")
    nasdaq_selected, nasdaq_diag = build_us_eligible(
        nasdaq_base, nasdaq_meta, screener, cutoff_ipo_year=args.us_ipo_cutoff_year
    )

    progress(5, total, "Building NYSE eligible universe")
    nyse_selected, nyse_diag = build_us_eligible(
        nyse_base, nyse_meta, screener, cutoff_ipo_year=args.us_ipo_cutoff_year
    )

    progress(6, total, "Fetching NSE listing metadata and building NSE eligible universe")
    nse_master = fetch_nse_equity()
    nse_selected, nse_diag = build_nse_eligible(nse_base, nse_master)

    progress(7, total, "Writing selected and diagnostics files")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    nasdaq_selected.to_csv(args.out_dir / "nasdaq_selected_eligible.csv", index=False)
    nyse_selected.to_csv(args.out_dir / "nyse_selected_eligible.csv", index=False)
    nse_selected.to_csv(args.out_dir / "nse_selected_eligible.csv", index=False)
    nasdaq_diag.to_csv(args.out_dir / "nasdaq_eligibility_diagnostics.csv", index=False)
    nyse_diag.to_csv(args.out_dir / "nyse_eligibility_diagnostics.csv", index=False)
    nse_diag.to_csv(args.out_dir / "nse_eligibility_diagnostics.csv", index=False)

    progress(8, total, "Completed")
    print(f"NASDAQ eligible: {len(nasdaq_selected)} / {len(nasdaq_base)}")
    print(f"NYSE eligible:   {len(nyse_selected)} / {len(nyse_base)}")
    print(f"NSE eligible:    {len(nse_selected)} / {len(nse_base)}")


if __name__ == "__main__":
    main()

