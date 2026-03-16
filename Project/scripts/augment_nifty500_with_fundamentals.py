#!/usr/bin/env python3
"""Augment the rebuilt NIFTY 500 daily feature panel with lagged Screener fundamentals."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup


ANNUAL_FEATURE_COLUMNS = [
    "pe_ratio_fy",
    "opm_pct_fy",
    "roce_pct_fy",
    "net_margin_fy",
    "debt_to_equity_fy",
    "sales_growth_fy",
]


def progress(step: int, total: int, message: str) -> None:
    print(f"[{step}/{total}] {message}")


def parse_number(text: str) -> float | None:
    raw = str(text).replace(",", "").replace("%", "").strip()
    if raw in {"", "-", "--", "—"}:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def scrape_section_table(soup: BeautifulSoup, section_id: str) -> pd.DataFrame:
    section = soup.find("section", {"id": section_id})
    if section is None:
        return pd.DataFrame()
    header_cells = section.select("thead th[data-date-key]")
    date_positions: list[tuple[int, pd.Timestamp]] = []
    for idx, th in enumerate(header_cells):
        value = th.get("data-date-key")
        try:
            date_positions.append((idx, pd.Timestamp(value)))
        except Exception:
            continue
    dates = [dt for _, dt in date_positions]
    rows: list[dict[str, object]] = []
    for tr in section.select("tbody tr"):
        cells = tr.find_all("td")
        if not cells:
            continue
        label = " ".join(cells[0].get_text(" ", strip=True).split())
        values = []
        for pos, _ in date_positions:
            cell_idx = 1 + pos
            td = cells[cell_idx] if cell_idx < len(cells) else None
            values.append(parse_number(td.get_text(" ", strip=True)) if td is not None else None)
        row = {"line_item": label}
        row.update({d: v for d, v in zip(dates, values)})
        rows.append(row)
    return pd.DataFrame(rows)


def fetch_symbol_fundamentals(symbol: str, session: requests.Session, timeout: int) -> tuple[pd.DataFrame, str]:
    for url in (
        f"https://www.screener.in/company/{symbol}/consolidated/",
        f"https://www.screener.in/company/{symbol}/",
    ):
        try:
            resp = session.get(url, timeout=timeout, allow_redirects=True)
            if resp.status_code != 200:
                continue
            soup = BeautifulSoup(resp.text, "html.parser")
            if soup.find("section", {"id": "profit-loss"}) is None:
                continue

            profit = scrape_section_table(soup, "profit-loss")
            balance = scrape_section_table(soup, "balance-sheet")
            ratios = scrape_section_table(soup, "ratios")

            values: dict[pd.Timestamp, dict[str, float]] = {}
            for table in (profit, balance, ratios):
                if table.empty:
                    continue
                for _, row in table.iterrows():
                    label = str(row["line_item"])
                    for col, val in row.items():
                        if col == "line_item" or pd.isna(val):
                            continue
                        values.setdefault(pd.Timestamp(col), {})[label] = float(val)

            if not values:
                continue

            out_rows: list[dict[str, object]] = []
            prev_sales: float | None = None
            for period_end in sorted(values):
                row = values[period_end]
                eps = row.get("EPS in Rs")
                sales = row.get("Sales +")
                net_profit = row.get("Net Profit +")
                opm = row.get("OPM %")
                roce = row.get("ROCE %")
                equity_capital = row.get("Equity Capital")
                reserves = row.get("Reserves")
                borrowings = row.get("Borrowings +")

                net_worth = None
                if equity_capital is not None and reserves is not None:
                    net_worth = equity_capital + reserves

                sales_growth = None
                if prev_sales is not None and prev_sales > 0 and sales is not None:
                    sales_growth = sales / prev_sales - 1.0
                if sales is not None:
                    prev_sales = sales

                out_rows.append(
                    {
                        "period_end": period_end,
                        "effective_date": period_end + pd.Timedelta(days=90),
                        "eps_fy": eps,
                        "opm_pct_fy": opm / 100.0 if opm is not None else None,
                        "roce_pct_fy": roce / 100.0 if roce is not None else None,
                        "net_margin_fy": (net_profit / sales) if sales and net_profit is not None else None,
                        "debt_to_equity_fy": (borrowings / net_worth) if net_worth and borrowings is not None else None,
                        "sales_growth_fy": sales_growth,
                    }
                )
            return pd.DataFrame(out_rows), url
        except Exception:
            continue
    return pd.DataFrame(), ""


def merge_symbol_daily(symbol_df: pd.DataFrame, fundamentals_df: pd.DataFrame) -> pd.DataFrame:
    out = symbol_df.sort_values("date").copy()
    if fundamentals_df.empty:
        for col in ANNUAL_FEATURE_COLUMNS:
            out[col] = pd.NA
        return out

    fdf = fundamentals_df.sort_values("effective_date").copy()
    out = pd.merge_asof(
        out,
        fdf,
        left_on="date",
        right_on="effective_date",
        direction="backward",
    )
    out["pe_ratio_fy"] = pd.NA
    pos_eps = out["eps_fy"].notna() & (out["eps_fy"] > 0)
    out.loc[pos_eps, "pe_ratio_fy"] = out.loc[pos_eps, "close_adj"] / out.loc[pos_eps, "eps_fy"]
    keep_cols = list(symbol_df.columns) + ANNUAL_FEATURE_COLUMNS
    return out[keep_cols]


def main() -> None:
    parser = argparse.ArgumentParser(description="Add lagged fundamental features to NIFTY 500 daily panel.")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path(
            "outputs/nifty500_2019_constituents_features_corrected/"
            "nifty500_2019_constituents_nse_daily_features_2019_to_latest.csv"
        ),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path(
            "outputs/nifty500_2019_constituents_features_fundamental/"
            "nifty500_2019_constituents_nse_daily_features_with_fundamentals.csv"
        ),
    )
    parser.add_argument("--sleep-seconds", type=float, default=0.2)
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()

    total_steps = 5
    progress(1, total_steps, f"Loading daily panel: {args.input_csv}")
    df = pd.read_csv(args.input_csv, parse_dates=["date"])
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    symbols = sorted(df["symbol"].unique().tolist())

    progress(2, total_steps, "Fetching annual fundamental tables from Screener")
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    augmented_parts: list[pd.DataFrame] = []
    source_rows: list[dict[str, object]] = []
    failure_rows: list[dict[str, object]] = []

    for idx, symbol in enumerate(symbols, start=1):
        print(f"    -> {idx}/{len(symbols)} {symbol}")
        fundamentals_df, source_url = fetch_symbol_fundamentals(symbol, session=session, timeout=args.timeout)
        sdf = df[df["symbol"] == symbol].copy()
        augmented_parts.append(merge_symbol_daily(sdf, fundamentals_df))
        if fundamentals_df.empty:
            failure_rows.append({"symbol": symbol, "status": "fail", "detail": "no_screener_fundamental_table"})
        else:
            source_rows.append(
                {
                    "symbol": symbol,
                    "source_url": source_url,
                    "annual_reports_loaded": int(len(fundamentals_df)),
                    "first_effective_date": str(fundamentals_df["effective_date"].min().date()),
                    "last_effective_date": str(fundamentals_df["effective_date"].max().date()),
                }
            )
        time.sleep(args.sleep_seconds)

    progress(3, total_steps, "Concatenating augmented panel")
    out = pd.concat(augmented_parts, ignore_index=True)
    out = out.sort_values(["symbol", "date"]).reset_index(drop=True)

    progress(4, total_steps, "Writing outputs")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)
    pd.DataFrame(source_rows).to_csv(args.output_csv.parent / "fundamental_source_links.csv", index=False)
    pd.DataFrame(failure_rows).to_csv(args.output_csv.parent / "fundamental_failures.csv", index=False)

    coverage = {col: float(out[col].notna().mean()) for col in ANNUAL_FEATURE_COLUMNS}
    summary = {
        "input_csv": str(args.input_csv.resolve()),
        "output_csv": str(args.output_csv.resolve()),
        "symbols": int(len(symbols)),
        "rows": int(len(out)),
        "feature_coverage": coverage,
        "scrape_success_symbols": int(len(source_rows)),
        "scrape_failed_symbols": int(len(failure_rows)),
        "fundamental_feature_columns": ANNUAL_FEATURE_COLUMNS,
        "report_lag_days": 90,
        "source_type": "Screener annual tables",
    }
    (args.output_csv.parent / "fundamental_summary.json").write_text(json.dumps(summary, indent=2))

    progress(5, total_steps, "Completed")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
