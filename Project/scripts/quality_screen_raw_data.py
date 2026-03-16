#!/usr/bin/env python3
"""Quality-screen downloaded OHLCV files using coverage, gaps, and liquidity rules."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yfinance as yf


@dataclass
class RuleSet:
    start: str
    end_exclusive: str
    benchmark: str
    min_coverage: float
    max_longest_missing: int
    min_nonzero_volume_ratio: float


RULES = {
    "NASDAQ": RuleSet(
        start="2013-01-01",
        end_exclusive="2018-01-01",
        benchmark="SPY",
        min_coverage=0.85,
        max_longest_missing=20,
        min_nonzero_volume_ratio=0.80,
    ),
    "NYSE": RuleSet(
        start="2013-01-01",
        end_exclusive="2018-01-01",
        benchmark="SPY",
        min_coverage=0.85,
        max_longest_missing=20,
        min_nonzero_volume_ratio=0.80,
    ),
    "NSE": RuleSet(
        start="2020-01-01",
        end_exclusive="2026-01-01",
        benchmark="^NSEI",
        min_coverage=0.85,
        max_longest_missing=20,
        min_nonzero_volume_ratio=0.80,
    ),
}


def progress(step: int, total: int, message: str) -> None:
    print(f"[{step}/{total}] {message}")


def max_true_run(mask: pd.Series) -> int:
    max_run = 0
    run = 0
    for flag in mask.astype(bool).tolist():
        if flag:
            run += 1
            if run > max_run:
                max_run = run
        else:
            run = 0
    return max_run


def expected_calendar(rule: RuleSet) -> pd.DatetimeIndex:
    try:
        df = yf.download(
            rule.benchmark,
            start=rule.start,
            end=rule.end_exclusive,
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        if not df.empty:
            idx = pd.to_datetime(df.index).tz_localize(None).normalize()
            idx = pd.DatetimeIndex(sorted(set(idx)))
            if len(idx) > 100:
                return idx
    except Exception:  # noqa: BLE001
        pass

    # Fallback if benchmark fetch fails.
    return pd.bdate_range(start=rule.start, end=pd.Timestamp(rule.end_exclusive) - pd.Timedelta(days=1))


def load_price_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"Date", "Close", "Volume"}
    if not required.issubset(set(df.columns)):
        return pd.DataFrame()
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.normalize()
    out = out.dropna(subset=["Date"]).drop_duplicates(subset=["Date"]).sort_values("Date")
    return out


def screen_exchange(
    exchange: str,
    metadata_path: Path,
    raw_dir: Path,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rule = RULES[exchange]
    meta = pd.read_csv(metadata_path)
    expected = expected_calendar(rule)
    expected_set = set(expected)
    expected_n = len(expected)

    included = meta[meta["included"] == True].copy()  # noqa: E712
    rows = []

    for ticker in included["ticker"].astype(str):
        fpath = raw_dir / f"{ticker}.csv"
        if not fpath.exists():
            rows.append(
                {
                    "exchange": exchange,
                    "ticker": ticker,
                    "coverage_ratio": 0.0,
                    "longest_missing_stretch": expected_n,
                    "nonzero_volume_ratio": 0.0,
                    "rows_present": 0,
                    "expected_rows": expected_n,
                    "quality_pass": False,
                    "quality_reason": "file_missing",
                }
            )
            continue

        px = load_price_file(fpath)
        if px.empty:
            rows.append(
                {
                    "exchange": exchange,
                    "ticker": ticker,
                    "coverage_ratio": 0.0,
                    "longest_missing_stretch": expected_n,
                    "nonzero_volume_ratio": 0.0,
                    "rows_present": 0,
                    "expected_rows": expected_n,
                    "quality_pass": False,
                    "quality_reason": "invalid_or_empty_file",
                }
            )
            continue

        px = px[px["Date"].isin(expected_set)].copy()
        present_dates = set(px["Date"])
        present_n = len(present_dates)
        coverage = present_n / expected_n if expected_n > 0 else 0.0

        is_missing = ~pd.Series(expected).isin(present_dates)
        longest_gap = max_true_run(is_missing)

        vol_ratio = (
            float((px["Volume"].fillna(0) > 0).sum()) / present_n if present_n > 0 else 0.0
        )

        reasons = []
        if coverage < rule.min_coverage:
            reasons.append(f"low_coverage<{rule.min_coverage:.2f}")
        if longest_gap > rule.max_longest_missing:
            reasons.append(f"long_gap>{rule.max_longest_missing}")
        if vol_ratio < rule.min_nonzero_volume_ratio:
            reasons.append(f"low_nonzero_volume<{rule.min_nonzero_volume_ratio:.2f}")

        passed = len(reasons) == 0
        rows.append(
            {
                "exchange": exchange,
                "ticker": ticker,
                "coverage_ratio": round(coverage, 6),
                "longest_missing_stretch": int(longest_gap),
                "nonzero_volume_ratio": round(vol_ratio, 6),
                "rows_present": int(present_n),
                "expected_rows": int(expected_n),
                "quality_pass": passed,
                "quality_reason": "pass" if passed else ";".join(reasons),
            }
        )

    metrics = pd.DataFrame(rows).sort_values(["quality_pass", "coverage_ratio", "ticker"], ascending=[False, False, True])
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / f"{exchange.lower()}_quality_metrics.csv", index=False)

    passed = metrics[metrics["quality_pass"] == True][["ticker"]].copy()  # noqa: E712
    failed = metrics[metrics["quality_pass"] == False][["ticker", "quality_reason"]].copy()  # noqa: E712
    passed.to_csv(out_dir / f"{exchange.lower()}_quality_pass_tickers.csv", index=False)
    failed.to_csv(out_dir / f"{exchange.lower()}_quality_fail_tickers.csv", index=False)

    merged = meta.merge(
        metrics[
            [
                "ticker",
                "coverage_ratio",
                "longest_missing_stretch",
                "nonzero_volume_ratio",
                "rows_present",
                "expected_rows",
                "quality_pass",
                "quality_reason",
            ]
        ],
        on="ticker",
        how="left",
    )
    merged["quality_pass"] = merged["quality_pass"].fillna(False)
    merged["quality_reason"] = merged["quality_reason"].fillna("not_included_by_universe_rule")
    merged.to_csv(out_dir / f"{exchange.lower()}_universe_metadata_quality_screened.csv", index=False)

    return metrics, merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Quality-screen downloaded OHLCV raw files.")
    parser.add_argument("--universe-dir", type=Path, default=Path("data/universe"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/quality"))
    args = parser.parse_args()

    total_steps = 5
    progress(1, total_steps, "Screening NASDAQ")
    nas_metrics, _ = screen_exchange(
        "NASDAQ",
        args.universe_dir / "nasdaq_universe_metadata.csv",
        args.raw_root / "nasdaq",
        args.out_dir,
    )

    progress(2, total_steps, "Screening NYSE")
    ny_metrics, _ = screen_exchange(
        "NYSE",
        args.universe_dir / "nyse_universe_metadata.csv",
        args.raw_root / "nyse",
        args.out_dir,
    )

    progress(3, total_steps, "Screening NSE")
    nse_metrics, _ = screen_exchange(
        "NSE",
        args.universe_dir / "nse_universe_metadata.csv",
        args.raw_root / "nse",
        args.out_dir,
    )

    summary = pd.DataFrame(
        [
            {
                "exchange": "NASDAQ",
                "quality_pass": int((nas_metrics["quality_pass"] == True).sum()),  # noqa: E712
                "quality_fail": int((nas_metrics["quality_pass"] == False).sum()),  # noqa: E712
            },
            {
                "exchange": "NYSE",
                "quality_pass": int((ny_metrics["quality_pass"] == True).sum()),  # noqa: E712
                "quality_fail": int((ny_metrics["quality_pass"] == False).sum()),  # noqa: E712
            },
            {
                "exchange": "NSE",
                "quality_pass": int((nse_metrics["quality_pass"] == True).sum()),  # noqa: E712
                "quality_fail": int((nse_metrics["quality_pass"] == False).sum()),  # noqa: E712
            },
        ]
    )
    summary.to_csv(args.out_dir / "quality_summary.csv", index=False)

    progress(4, total_steps, "Writing quality summary")
    print(summary.to_string(index=False))

    progress(5, total_steps, "Completed")
    print(f"Quality outputs: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()

