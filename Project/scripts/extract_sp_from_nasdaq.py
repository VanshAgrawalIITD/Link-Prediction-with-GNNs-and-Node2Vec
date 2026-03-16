#!/usr/bin/env python3
"""Extract S&P lists from web and intersect with NASDAQ ticker universe."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

SP100_URL = "https://en.wikipedia.org/wiki/S%26P_100"
SP400_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"
SP600_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"


def progress(step: int, total: int, msg: str) -> None:
    print(f"[{step}/{total}] {msg}")


def normalize_symbol(symbol: str) -> str:
    return str(symbol).strip().upper()


def symbol_variants(symbol: str) -> set[str]:
    s = normalize_symbol(symbol)
    return {
        s,
        s.replace(".", "-"),
        s.replace("-", "."),
        s.replace("/", "-"),
        s.replace("/", "."),
    }


def fetch_html(url: str) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        )
    }
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.text


def extract_symbols_from_wiki_table(url: str) -> list[str]:
    html = fetch_html(url)
    soup = BeautifulSoup(html, "html.parser")
    tables = soup.select("table.wikitable")

    for table in tables:
        header_cells = table.select("tr th")
        headers = [h.get_text(" ", strip=True).lower() for h in header_cells]
        symbol_idx = None
        for idx, h in enumerate(headers):
            if "symbol" in h or "ticker" in h:
                symbol_idx = idx
                break
        if symbol_idx is None:
            continue

        symbols: list[str] = []
        rows = table.select("tr")[1:]
        for row in rows:
            cells = row.select("td")
            if not cells or symbol_idx >= len(cells):
                continue
            text = cells[symbol_idx].get_text(" ", strip=True)
            text = normalize_symbol(text)
            if text:
                symbols.append(text)
        if symbols:
            return sorted(set(symbols))

    raise RuntimeError(f"Could not find a constituent table with Symbol/Ticker column at {url}")


def intersection_with_nasdaq(source_symbols: list[str], nasdaq_set: set[str]) -> list[str]:
    out: list[str] = []
    for sym in sorted(set(source_symbols)):
        if symbol_variants(sym) & nasdaq_set:
            out.append(sym)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Get S&P100 and S&P1000 symbols that appear in NASDAQ ticker list."
    )
    parser.add_argument(
        "--nasdaq-file",
        type=Path,
        default=Path("data/tickers/nasdaq_tickers.csv"),
        help="Path to nasdaq_tickers.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/tickers"),
        help="Output directory for filtered CSVs",
    )
    args = parser.parse_args()

    total = 8
    t0 = time.perf_counter()

    progress(1, total, f"Loading NASDAQ ticker file: {args.nasdaq_file}")
    nas_df = pd.read_csv(args.nasdaq_file)
    if "ticker" not in nas_df.columns:
        raise ValueError("NASDAQ file must contain a 'ticker' column.")
    nasdaq_set = set(nas_df["ticker"].astype(str).str.strip().str.upper().tolist())
    print(f"    -> NASDAQ symbols loaded: {len(nasdaq_set)}")

    progress(2, total, "Fetching S&P 100 constituents")
    sp100 = extract_symbols_from_wiki_table(SP100_URL)
    print(f"    -> S&P 100 symbols fetched: {len(sp100)}")

    progress(3, total, "Fetching S&P 400 constituents")
    sp400 = extract_symbols_from_wiki_table(SP400_URL)
    print(f"    -> S&P 400 symbols fetched: {len(sp400)}")

    progress(4, total, "Fetching S&P 600 constituents")
    sp600 = extract_symbols_from_wiki_table(SP600_URL)
    print(f"    -> S&P 600 symbols fetched: {len(sp600)}")

    progress(5, total, "Constructing S&P 1000 = S&P 400 + S&P 600")
    sp1000 = sorted(set(sp400 + sp600))
    print(f"    -> S&P 1000 symbols built: {len(sp1000)}")

    progress(6, total, "Intersecting with NASDAQ symbol list")
    sp100_in_nasdaq = intersection_with_nasdaq(sp100, nasdaq_set)
    sp1000_in_nasdaq = intersection_with_nasdaq(sp1000, nasdaq_set)
    print(f"    -> S&P 100 in NASDAQ: {len(sp100_in_nasdaq)}")
    print(f"    -> S&P 1000 in NASDAQ: {len(sp1000_in_nasdaq)}")

    progress(7, total, f"Writing outputs to: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ticker": sp100_in_nasdaq}).to_csv(
        args.output_dir / "sp100_from_nasdaq.csv", index=False
    )
    pd.DataFrame({"ticker": sp1000_in_nasdaq}).to_csv(
        args.output_dir / "sp1000_from_nasdaq.csv", index=False
    )

    progress(8, total, "Completed")
    elapsed = time.perf_counter() - t0
    print(f"Elapsed: {elapsed:.2f}s")
    print(f"Saved: {(args.output_dir / 'sp100_from_nasdaq.csv').resolve()}")
    print(f"Saved: {(args.output_dir / 'sp1000_from_nasdaq.csv').resolve()}")


if __name__ == "__main__":
    main()

