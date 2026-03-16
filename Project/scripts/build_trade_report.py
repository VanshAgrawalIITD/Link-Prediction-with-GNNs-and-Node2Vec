#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build day-by-day portfolio and trade history reports from daily selections."
    )
    parser.add_argument(
        "--input",
        action="append",
        nargs=2,
        metavar=("PERIOD", "RESULT_DIR"),
        required=True,
        help="Pair of period label and result directory containing daily_selections.csv and daily_metrics.csv",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def format_ranked_symbols(day_df: pd.DataFrame) -> str:
    ordered = day_df.sort_values(["selected_rank", "symbol"], kind="stable")
    return "|".join(f"{int(row.selected_rank)}:{row.symbol}" for row in ordered.itertuples())


def format_symbol_list(symbols: set[str], rank_map: dict[str, int] | None = None) -> str:
    if not symbols:
        return ""
    if rank_map is None:
        return "|".join(sorted(symbols))
    return "|".join(
        f"{rank_map[symbol]}:{symbol}" if symbol in rank_map else symbol
        for symbol in sorted(symbols, key=lambda symbol: (rank_map.get(symbol, 10**9), symbol))
    )


def build_reports_for_period(period: str, result_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    selections_path = result_dir / "daily_selections.csv"
    daily_metrics_path = result_dir / "daily_metrics.csv"
    selections = pd.read_csv(selections_path, parse_dates=["date"])
    daily_metrics = pd.read_csv(daily_metrics_path, parse_dates=["date"])

    if selections.empty:
        raise RuntimeError(f"No selections found in {selections_path}")

    selections = selections.sort_values(["date", "selected_rank", "symbol"], kind="stable").copy()
    daily_metrics = daily_metrics.sort_values(["date"], kind="stable").copy()

    daily_rows: list[dict[str, object]] = []
    trade_rows: list[dict[str, object]] = []
    open_trades: dict[str, dict[str, object]] = {}
    previous_symbols: set[str] = set()

    selections_by_date = {date: frame.copy() for date, frame in selections.groupby("date", sort=True)}

    for metric_row in daily_metrics.itertuples():
        date = metric_row.date
        day_df = selections_by_date.get(date)
        if day_df is None:
            day_df = selections.iloc[0:0].copy()

        current_symbols = set(day_df["symbol"].astype(str))
        rank_map = {
            str(row.symbol): int(row.selected_rank)
            for row in day_df[["symbol", "selected_rank"]].itertuples(index=False)
        }

        buys = current_symbols - previous_symbols
        sells = previous_symbols - current_symbols
        holds = current_symbols & previous_symbols

        for row in day_df.itertuples():
            symbol = str(row.symbol)
            trade = open_trades.get(symbol)
            if trade is None:
                open_trades[symbol] = {
                    "period": period,
                    "symbol": symbol,
                    "entry_date": date,
                    "entry_rank": int(row.selected_rank),
                    "last_held_date": date,
                    "holding_days": 1,
                    "rank_sum": int(row.selected_rank),
                    "best_rank": int(row.selected_rank),
                    "worst_rank": int(row.selected_rank),
                    "holding_period_return": float(row.realized_return_1d),
                }
            else:
                trade["last_held_date"] = date
                trade["holding_days"] = int(trade["holding_days"]) + 1
                trade["rank_sum"] = int(trade["rank_sum"]) + int(row.selected_rank)
                trade["best_rank"] = min(int(trade["best_rank"]), int(row.selected_rank))
                trade["worst_rank"] = max(int(trade["worst_rank"]), int(row.selected_rank))
                trade["holding_period_return"] = (1.0 + float(trade["holding_period_return"])) * (
                    1.0 + float(row.realized_return_1d)
                ) - 1.0

        for symbol in sorted(sells):
            trade = open_trades.pop(symbol)
            trade_rows.append(
                {
                    "period": trade["period"],
                    "symbol": trade["symbol"],
                    "entry_date": pd.Timestamp(trade["entry_date"]).date().isoformat(),
                    "last_held_date": pd.Timestamp(trade["last_held_date"]).date().isoformat(),
                    "exit_date": pd.Timestamp(date).date().isoformat(),
                    "status": "CLOSED",
                    "holding_days": int(trade["holding_days"]),
                    "entry_rank": int(trade["entry_rank"]),
                    "avg_rank": float(trade["rank_sum"]) / float(trade["holding_days"]),
                    "best_rank": int(trade["best_rank"]),
                    "worst_rank": int(trade["worst_rank"]),
                    "holding_period_return": float(trade["holding_period_return"]),
                }
            )

        daily_rows.append(
            {
                "period": period,
                "date": pd.Timestamp(date).date().isoformat(),
                "selected_count": int(metric_row.selected_count),
                "portfolio_return_1d": float(metric_row.portfolio_return_1d),
                "turnover": float(metric_row.turnover),
                "selected_symbols": format_ranked_symbols(day_df),
                "buys": format_symbol_list(buys, rank_map),
                "holds": format_symbol_list(holds, rank_map),
                "sells": format_symbol_list(sells),
            }
        )

        previous_symbols = current_symbols

    last_date = daily_metrics["date"].max()
    for symbol in sorted(open_trades):
        trade = open_trades[symbol]
        trade_rows.append(
            {
                "period": trade["period"],
                "symbol": trade["symbol"],
                "entry_date": pd.Timestamp(trade["entry_date"]).date().isoformat(),
                "last_held_date": pd.Timestamp(trade["last_held_date"]).date().isoformat(),
                "exit_date": "",
                "status": "OPEN_AT_END",
                "holding_days": int(trade["holding_days"]),
                "entry_rank": int(trade["entry_rank"]),
                "avg_rank": float(trade["rank_sum"]) / float(trade["holding_days"]),
                "best_rank": int(trade["best_rank"]),
                "worst_rank": int(trade["worst_rank"]),
                "holding_period_return": float(trade["holding_period_return"]),
            }
        )

    return pd.DataFrame(daily_rows), pd.DataFrame(trade_rows)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    daily_frames: list[pd.DataFrame] = []
    trade_frames: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, str]] = []

    for period, result_dir_text in args.input:
        result_dir = Path(result_dir_text)
        daily_df, trade_df = build_reports_for_period(period=period, result_dir=result_dir)
        daily_frames.append(daily_df)
        trade_frames.append(trade_df)
        manifest_rows.append({"period": period, "result_dir": str(result_dir)})

    daily_report = pd.concat(daily_frames, ignore_index=True)
    trade_history = pd.concat(trade_frames, ignore_index=True)
    manifest = pd.DataFrame(manifest_rows)

    daily_report.to_csv(args.out_dir / "daily_portfolio_report.csv", index=False)
    trade_history.to_csv(args.out_dir / "trade_history.csv", index=False)
    manifest.to_csv(args.out_dir / "source_manifest.csv", index=False)


if __name__ == "__main__":
    main()
