#!/usr/bin/env python3
"""Rebuild the NIFTY 500 feature dataset using the early-2019 constituent universe."""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import pandas as pd

from collect_nifty500_current_features import (
    compute_features,
    fetch_csv_from_urls,
    fetch_yahoo_adj_close,
    pick_sample_rows,
)

CURRENT_URLS = [
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
]
ARCHIVE_2019_URL = [
    "https://web.archive.org/web/20190201175107if_/http://niftyindices.com/IndexConstituent/ind_nifty500list.csv",
]


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Symbol"] = out["Symbol"].astype(str).str.strip().str.upper()
    out["ISIN Code"] = out["ISIN Code"].astype(str).str.strip().str.upper()
    out["Company Name"] = out["Company Name"].astype(str).str.strip()
    return out


def canonical_name(value: str) -> str:
    return "".join(ch for ch in value.upper() if ch.isalnum())


def build_mapping(old_df: pd.DataFrame, current_df: pd.DataFrame) -> pd.DataFrame:
    current_lookup = current_df.set_index("ISIN Code", drop=False)
    current_symbol_lookup = current_df.set_index("Symbol", drop=False)
    current_df = current_df.copy()
    current_df["company_key"] = current_df["Company Name"].map(canonical_name)
    current_name_lookup = current_df.set_index("company_key", drop=False)
    rows: list[dict[str, str]] = []
    for _, row in old_df.iterrows():
        isin = row["ISIN Code"]
        current_row = current_lookup.loc[isin] if isin in current_lookup.index else None
        current_symbol = ""
        current_name = ""
        membership_status = "2019_only"
        fetch_symbol = row["Symbol"]
        match_basis = "unmatched"
        if current_row is not None:
            if isinstance(current_row, pd.DataFrame):
                current_row = current_row.iloc[0]
            current_symbol = str(current_row["Symbol"]).strip().upper()
            current_name = str(current_row["Company Name"]).strip()
            fetch_symbol = current_symbol or row["Symbol"]
            membership_status = "common_same_symbol" if current_symbol == row["Symbol"] else "common_renamed"
            match_basis = "isin"
        elif row["Symbol"] in current_symbol_lookup.index:
            current_row = current_symbol_lookup.loc[row["Symbol"]]
            if isinstance(current_row, pd.DataFrame):
                current_row = current_row.iloc[0]
            current_symbol = str(current_row["Symbol"]).strip().upper()
            current_name = str(current_row["Company Name"]).strip()
            fetch_symbol = current_symbol or row["Symbol"]
            membership_status = "common_same_symbol_reissued"
            match_basis = "symbol"
        else:
            old_name_key = canonical_name(row["Company Name"])
            if old_name_key in current_name_lookup.index:
                current_row = current_name_lookup.loc[old_name_key]
                if isinstance(current_row, pd.DataFrame):
                    current_row = current_row.iloc[0]
                current_symbol = str(current_row["Symbol"]).strip().upper()
                current_name = str(current_row["Company Name"]).strip()
                fetch_symbol = current_symbol or row["Symbol"]
                membership_status = "common_name_matched"
                match_basis = "company_name"
        rows.append(
            {
                "isin": isin,
                "company_name_2019": row["Company Name"],
                "symbol_2019": row["Symbol"],
                "company_name_current": current_name,
                "symbol_current": current_symbol,
                "fetch_symbol": fetch_symbol,
                "membership_status": membership_status,
                "match_basis": match_basis,
            }
        )
    mapping = pd.DataFrame(rows).drop_duplicates(subset=["isin"]).sort_values(["membership_status", "fetch_symbol"])
    return mapping.reset_index(drop=True)


def fetch_missing_symbols(symbols: list[str], start: str, end_inclusive: str, sleep_seconds: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    failures: list[dict[str, str]] = []
    frames: list[pd.DataFrame] = []
    end_exclusive = (pd.Timestamp(end_inclusive) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for idx, symbol in enumerate(symbols, start=1):
        print(f"    -> Fetching missing {idx}/{len(symbols)} {symbol}")
        price_df = fetch_yahoo_adj_close(symbol, start=start, end_exclusive=end_exclusive)
        if price_df.empty:
            failures.append(
                {
                    "symbol": symbol,
                    "status": "fail",
                    "detail": "missing_or_empty_adj_close_history",
                    "source_url": f"https://finance.yahoo.com/quote/{symbol}.NS/history/",
                }
            )
            time.sleep(sleep_seconds)
            continue
        frames.append(compute_features(price_df, symbol))
        time.sleep(sleep_seconds)
    features = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return features, pd.DataFrame(failures)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild 2019-point-in-time NIFTY 500 dataset.")
    parser.add_argument(
        "--current-dataset",
        type=Path,
        default=Path("outputs/nifty500_current_features/nifty500_current_nse_daily_features_2019_to_latest.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/nifty500_2019_constituents_features"),
    )
    parser.add_argument("--start", type=str, default="2019-01-01")
    parser.add_argument("--end", type=str, default=str(date.today()))
    parser.add_argument("--sleep-seconds", type=float, default=0.2)
    args = parser.parse_args()

    print("[1/6] Loading archived 2019 and current constituent lists")
    old_df, old_src = fetch_csv_from_urls(ARCHIVE_2019_URL, "Symbol")
    current_df, current_src = fetch_csv_from_urls(CURRENT_URLS, "Symbol")
    old_df = normalize(old_df)
    current_df = normalize(current_df)

    print("[2/6] Building ISIN-based mapping")
    mapping = build_mapping(old_df, current_df)
    old_isins = set(old_df["ISIN Code"])
    current_only = current_df[~current_df["ISIN Code"].isin(old_isins)].copy()
    current_only = current_only.rename(
        columns={"Company Name": "company_name_current", "Symbol": "symbol_current", "ISIN Code": "isin"}
    )[["isin", "company_name_current", "symbol_current"]].sort_values("symbol_current")

    print("[3/6] Reusing current-universe features where possible")
    current_features = pd.read_csv(args.current_dataset)
    desired_symbols = set(mapping["fetch_symbol"])
    reuse_symbols = set(mapping.loc[mapping["membership_status"] != "2019_only", "fetch_symbol"])
    reused = current_features[current_features["symbol"].isin(reuse_symbols)].copy()
    reused_symbols = set(reused["symbol"].unique())
    missing_symbols = sorted(desired_symbols - reused_symbols)

    print("[4/6] Fetching 2019-only or renamed symbols absent from current dataset")
    fetched, failures = fetch_missing_symbols(missing_symbols, start=args.start, end_inclusive=args.end, sleep_seconds=args.sleep_seconds)

    print("[5/6] Writing rebuilt dataset and manifests")
    combined = pd.concat([reused, fetched], ignore_index=True) if not fetched.empty else reused
    combined = combined.drop_duplicates(subset=["date", "symbol"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    final_symbols = set(combined["symbol"].unique())
    missing_after_fetch = mapping[~mapping["fetch_symbol"].isin(final_symbols)].copy()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = args.output_dir / "nifty500_2019_constituents_nse_daily_features_2019_to_latest.csv"
    combined.to_csv(dataset_path, index=False)
    mapping.to_csv(args.output_dir / "constituent_mapping_2019_vs_current.csv", index=False)
    current_only.to_csv(args.output_dir / "current_only_companies_removed.csv", index=False)
    failures.to_csv(args.output_dir / "download_failures.csv", index=False)
    missing_after_fetch.to_csv(args.output_dir / "2019_constituents_without_features.csv", index=False)
    source_links = mapping[["fetch_symbol"]].drop_duplicates().rename(columns={"fetch_symbol": "symbol"})
    source_links["constituent_2019_source_url"] = old_src
    source_links["current_source_url"] = current_src
    source_links["price_source_url"] = source_links["symbol"].map(
        lambda s: f"https://finance.yahoo.com/quote/{s}.NS/history/"
    )
    source_links.to_csv(args.output_dir / "source_links_by_symbol.csv", index=False)
    sample_symbols = sorted(combined["symbol"].unique())[:3] if not combined.empty else []
    pick_sample_rows(combined, sample_symbols).to_csv(args.output_dir / "sample_rows_3_symbols.csv", index=False)

    print("[6/6] Writing summary")
    summary = {
        "universe_basis": "official_archived_nifty500_snapshot_2019_02_01",
        "survivorship_bias": False,
        "archive_source_url": old_src,
        "current_source_url": current_src,
        "date_start": args.start,
        "date_end_inclusive": args.end,
        "archived_constituent_rows": int(len(old_df)),
        "archived_constituent_unique_isin": int(old_df["ISIN Code"].nunique()),
        "common_isin_with_current": int((set(old_df["ISIN Code"]) & set(current_df["ISIN Code"])).__len__()),
        "current_only_companies_removed": int(len(current_only)),
        "renamed_or_symbol_changed_common_companies": int((mapping["membership_status"] == "common_renamed").sum()),
        "same_symbol_reissued_matches": int((mapping["membership_status"] == "common_same_symbol_reissued").sum()),
        "company_name_matches": int((mapping["membership_status"] == "common_name_matched").sum()),
        "reused_symbols_from_current_dataset": int(len(reused_symbols)),
        "fetched_missing_symbols": int(fetched["symbol"].nunique()) if not fetched.empty else 0,
        "failed_symbols": int(len(missing_after_fetch)),
        "final_symbol_count": int(combined["symbol"].nunique()) if not combined.empty else 0,
        "row_count": int(len(combined)),
        "output_dataset": str(dataset_path.resolve()),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
