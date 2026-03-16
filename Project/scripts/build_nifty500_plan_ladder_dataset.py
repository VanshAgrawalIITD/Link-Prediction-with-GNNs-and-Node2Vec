#!/usr/bin/env python3
"""Build a plan-ladder-compatible processed dataset from the rebuilt NIFTY 500 feature panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def assign_split(ts: pd.Timestamp, train_end: pd.Timestamp, valid_end: pd.Timestamp) -> str:
    if ts <= train_end:
        return "train"
    if ts <= valid_end:
        return "valid"
    return "test"


def lag_feature_columns(df: pd.DataFrame, cols: list[str], lag_days: int) -> pd.DataFrame:
    if lag_days <= 0:
        return df
    out = df.copy()
    out[cols] = out.groupby("symbol", group_keys=False)[cols].shift(lag_days)
    return out


def build_feature_frame(df: pd.DataFrame, feature_set: str) -> tuple[pd.DataFrame, list[str], bool]:
    if feature_set == "raw":
        feat_cols = [c for c in df.columns if c not in {"market", "date", "symbol", "open", "close", "close_adj"}]
        out = df[["market", "date", "symbol", *feat_cols]].copy()
        return out, feat_cols, True

    if feature_set == "close_rel_ma":
        required_cols = ["close_adj", "ma_5", "ma_10", "ma_20", "ma_30"]
        valid_rows = df[required_cols].notna().all(axis=1)
        for ma_col in required_cols[1:]:
            valid_rows &= df[ma_col].abs() > 1e-8
        filtered = df.loc[valid_rows].copy()
        out = filtered[["market", "date", "symbol", "close_adj"]].copy()
        for window in (5, 10, 20, 30):
            ma_col = f"ma_{window}"
            feat_col = f"close_rel_ma_{window}"
            out[feat_col] = filtered["close_adj"] / filtered[ma_col] - 1.0
        feat_cols = ["close_adj", "close_rel_ma_5", "close_rel_ma_10", "close_rel_ma_20", "close_rel_ma_30"]
        return out, feat_cols, False

    raise ValueError(f"Unsupported feature_set={feature_set}")


def build_label_frame(df: pd.DataFrame, label_mode: str) -> pd.DataFrame:
    labels = df[["market", "date", "symbol", "open", "close", "close_adj"]].copy()
    if label_mode == "close_to_close":
        labels["ret_1d_fwd"] = labels.groupby("symbol")["close_adj"].shift(-1) / labels["close_adj"] - 1.0
    elif label_mode == "intraday_open_to_close":
        valid_open = labels["open"].abs() > 1e-8
        labels["ret_1d_fwd"] = pd.NA
        labels.loc[valid_open, "ret_1d_fwd"] = labels.loc[valid_open, "close"] / labels.loc[valid_open, "open"] - 1.0
    else:
        raise ValueError(f"Unsupported label_mode={label_mode}")
    return labels.drop(columns=["open", "close", "close_adj"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed plan-ladder files for IN_NSE.")
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=Path(
            "outputs/nifty500_2019_constituents_features_corrected/"
            "nifty500_2019_constituents_nse_daily_features_2019_to_latest.csv"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/nifty500_2019_plan_ladder_data"),
    )
    parser.add_argument(
        "--feature-set",
        type=str,
        default="close_rel_ma",
        choices=["raw", "close_rel_ma"],
        help="Feature preset. 'close_rel_ma' uses close_adj plus close/MA_k - 1 for k in {5,10,20,30}.",
    )
    parser.add_argument(
        "--label-mode",
        type=str,
        default="close_to_close",
        choices=["close_to_close", "intraday_open_to_close"],
        help="Target return. 'close_to_close' matches the existing next-day adjusted-close target. "
        "'intraday_open_to_close' uses same-day close/open - 1 and automatically lags features by one trading day.",
    )
    parser.add_argument("--date-start", type=str, default=None, help="Optional inclusive start date filter (YYYY-MM-DD).")
    parser.add_argument("--date-end", type=str, default=None, help="Optional inclusive end date filter (YYYY-MM-DD).")
    parser.add_argument(
        "--train-end",
        type=str,
        default="2023-12-31",
        help="Inclusive train split end date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--valid-end",
        type=str,
        default="2024-12-31",
        help="Inclusive validation split end date (YYYY-MM-DD).",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.features_csv, parse_dates=["date"])
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    df["market"] = "IN_NSE"
    required_price_cols = {"open", "close", "close_adj"}
    missing_price_cols = required_price_cols - set(df.columns)
    if missing_price_cols:
        raise RuntimeError(
            "Missing required raw price columns in features CSV: "
            f"{sorted(missing_price_cols)}. Rebuild the raw NSE feature panel with the updated collector first."
        )

    train_end = pd.Timestamp(args.train_end)
    valid_end = pd.Timestamp(args.valid_end)
    if train_end >= valid_end:
        raise ValueError(f"train_end must be before valid_end, got {train_end.date()} and {valid_end.date()}")

    features, feat_cols, allow_imputation = build_feature_frame(df, feature_set=args.feature_set)
    if not feat_cols:
        raise RuntimeError(f"No feature columns found in {args.features_csv}")

    feature_lag_days = 1 if args.label_mode == "intraday_open_to_close" else 0
    features = lag_feature_columns(features, feat_cols, lag_days=feature_lag_days)

    if allow_imputation:
        # Cross-sectional median fill keeps symbols with missing scraped fundamentals.
        for col in feat_cols:
            if features[col].isna().any():
                features[col] = features.groupby("date")[col].transform(lambda s: s.fillna(s.median()))
                if features[col].isna().any():
                    features[col] = features[col].fillna(features[col].median())

    labels = build_label_frame(df, label_mode=args.label_mode)

    if args.date_start:
        features = features[features["date"] >= pd.Timestamp(args.date_start)].copy()
        labels = labels[labels["date"] >= pd.Timestamp(args.date_start)].copy()
    if args.date_end:
        features = features[features["date"] <= pd.Timestamp(args.date_end)].copy()
        labels = labels[labels["date"] <= pd.Timestamp(args.date_end)].copy()

    features = features.dropna(subset=feat_cols).copy()
    labels["ret_1d_fwd"] = pd.to_numeric(labels["ret_1d_fwd"], errors="coerce")
    labels = labels.dropna(subset=["ret_1d_fwd"]).copy()
    if features.empty or labels.empty:
        raise RuntimeError("No rows remain after applying date filters and label/feature construction.")

    labels = labels.merge(features[["market", "date", "symbol"]], on=["market", "date", "symbol"], how="inner")
    labels["rank_label"] = labels.groupby(["market", "date"])["ret_1d_fwd"].rank(method="average", pct=True)

    split_dates = (
        features[["market", "date"]]
        .drop_duplicates()
        .sort_values(["market", "date"])
        .assign(split=lambda x: x["date"].map(lambda ts: assign_split(ts, train_end=train_end, valid_end=valid_end)))
    )

    dataset_stats = (
        split_dates.assign(year=lambda x: x["date"].dt.year)
        .groupby(["market", "split"], as_index=False)
        .agg(num_days=("date", "nunique"), start_date=("date", "min"), end_date=("date", "max"))
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.out_dir / "node_features_daily.csv", index=False)
    labels.to_csv(args.out_dir / "labels_daily.csv", index=False)
    split_dates.to_csv(args.out_dir / "split_dates.csv", index=False)
    dataset_stats.to_csv(args.out_dir / "dataset_stats.csv", index=False)

    summary = {
        "source_features_csv": str(args.features_csv.resolve()),
        "output_dir": str(args.out_dir.resolve()),
        "market": "IN_NSE",
        "feature_rows": int(len(features)),
        "label_rows": int(len(labels)),
        "symbols": int(features["symbol"].nunique()),
        "date_start": str(features["date"].min().date()),
        "date_end": str(features["date"].max().date()),
        "feature_set": args.feature_set,
        "label_mode": args.label_mode,
        "feature_lag_days": feature_lag_days,
        "feature_columns": feat_cols,
        "feature_imputation": "cross_sectional_median" if allow_imputation else "none_drop_invalid_ma_rows",
        "split_rule": {
            "train": f"up to {train_end.date()}",
            "valid": f"{(train_end + pd.Timedelta(days=1)).date()} to {valid_end.date()}",
            "test": f"{(valid_end + pd.Timedelta(days=1)).date()} onward",
        },
    }
    (args.out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
