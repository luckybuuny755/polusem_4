# -*- coding: utf-8 -*-
"""Polusem control 4: anomalous respondent detection for SoS."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

Z_DAY_THRESHOLD = 3.5
Z_HIST_THRESHOLD = 4.0
MIN_GROUP_SIZE_DAY = 5
MIN_HIST_DAYS = 3
MIN_HIST_BASE = 2
SHARE_DOMINANCE = 0.9
SHARE_SOLO = 0.99
MIN_COUNT_ROWS = 3
MIN_COUNT_ROWS_DAY = 2
MIN_COUNT_ROWS_SOLO = 5

CATEGORY_COL = "CategoryDelivery"
RAW_CATEGORY_COL = "CategoryNameDelivery"

DEMO_COLS = [
    "\u041f\u043e\u043b",
    "\u0412\u043e\u0437\u0440\u0430\u0441\u0442",
    "\u0420\u0435\u0433\u0438\u043e\u043d",
    "\u0424\u0435\u0434\u0435\u0440\u0430\u043b\u044c\u043d\u044b\u0439_\u043e\u043a\u0440\u0443\u0433",
    "\u041a\u043e\u043b\u0438\u0447\u0435\u0441\u0442\u0432\u043e_\u0434\u0435\u0442\u0435\u0439",
    "\u0417\u0430\u043d\u044f\u0442\u043e\u0441\u0442\u044c",
    "\u0414\u043e\u0445\u043e\u0434",
]
RESOURCE_COLS = ["ResourceName", "ResourceType", "Platform", "UseType"]
CATEGORY_LEVEL_COLS = ["CategoryDelivery", "Category1", "Category2", "Category3"]


def mad_z(values: np.ndarray, value: float) -> float:
    if len(values) == 0:
        return 0.0
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    if mad == 0:
        mad = np.mean(np.abs(values - median))
    if mad == 0:
        return 0.0
    return 0.6745 * (value - median) / mad


def load_data(data_dir: Path) -> pd.DataFrame:
    files = sorted(data_dir.glob("month=*/part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"Parquet files not found in {data_dir}")

    df = pd.concat((pd.read_parquet(path) for path in files), ignore_index=True)
    if RAW_CATEGORY_COL in df.columns and CATEGORY_COL not in df.columns:
        df = df.rename(columns={RAW_CATEGORY_COL: CATEGORY_COL})

    df = df[(df["BrandinDelivery"] == 1) & df[CATEGORY_COL].notna() & (df[CATEGORY_COL] != "")]
    df["Weight"] = pd.to_numeric(df["Weight"], errors="coerce")
    df["researchdate"] = pd.to_datetime(df["researchdate"])
    return df


def compute_daily_ots(df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby(
            ["SubjectID", "researchdate", CATEGORY_COL, "BrandID", "Brand"],
            as_index=False,
        )
        .agg(count_rows=("SubjectID", "size"))
    )
    daily_weight = (
        df.groupby(["SubjectID", "researchdate"], as_index=False)["Weight"]
        .median()
    )
    agg = agg.merge(daily_weight, on=["SubjectID", "researchdate"], how="left")
    agg["daily_ots"] = agg["Weight"] * agg["count_rows"]
    return agg


def enrich_with_scores(agg: pd.DataFrame) -> pd.DataFrame:
    enriched = agg.copy()

    brand_day = (
        enriched.groupby([CATEGORY_COL, "BrandID", "researchdate"], as_index=False)
        .agg(total_ots=("daily_ots", "sum"), n_resp=("SubjectID", "count"))
    )
    enriched = enriched.merge(brand_day, on=[CATEGORY_COL, "BrandID", "researchdate"], how="left")
    enriched["share"] = enriched["daily_ots"] / enriched["total_ots"]

    z_day = pd.Series(np.nan, index=enriched.index, dtype=float)
    for _, group in enriched.groupby([CATEGORY_COL, "BrandID", "researchdate"], sort=False):
        if len(group) < MIN_GROUP_SIZE_DAY:
            continue
        log_values = np.log1p(group["daily_ots"].to_numpy(dtype=float))
        z_day.loc[group.index] = [mad_z(log_values, np.log1p(v)) for v in group["daily_ots"]]
    enriched["z_day"] = z_day

    enriched["z_hist"] = np.nan
    for _, group in enriched.groupby(["SubjectID", CATEGORY_COL, "BrandID"], sort=False):
        if len(group) < MIN_HIST_DAYS:
            continue
        for idx, row in group.iterrows():
            others = group.loc[group["researchdate"] != row["researchdate"], "daily_ots"].to_numpy(dtype=float)
            if len(others) >= MIN_HIST_BASE:
                enriched.at[idx, "z_hist"] = mad_z(np.log1p(others), np.log1p(row["daily_ots"]))

    cat_q99_ots = enriched.groupby(CATEGORY_COL)["daily_ots"].quantile(0.99)
    cat_q995_cnt = enriched.groupby(CATEGORY_COL)["count_rows"].quantile(0.995)
    enriched["cat_q99_ots"] = enriched[CATEGORY_COL].map(cat_q99_ots)
    enriched["cat_q995_cnt"] = enriched[CATEGORY_COL].map(cat_q995_cnt)
    enriched["brand_day_median"] = enriched.groupby([CATEGORY_COL, "BrandID", "researchdate"])["daily_ots"].transform("median")
    return enriched


def detect_anomalies(enriched: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    day_rule = (
        (enriched["n_resp"] >= MIN_GROUP_SIZE_DAY)
        & (enriched["z_day"] > Z_DAY_THRESHOLD)
        & (enriched["daily_ots"] > enriched["brand_day_median"])
        & (enriched["count_rows"] >= MIN_COUNT_ROWS_DAY)
    )
    hist_rule = (
        (enriched["z_hist"] > Z_HIST_THRESHOLD)
        & (enriched["count_rows"] >= MIN_COUNT_ROWS)
        & (enriched["daily_ots"] >= enriched["cat_q99_ots"] * 0.5)
    )
    dominance_rule = (
        (enriched["n_resp"] >= 3)
        & (enriched["share"] >= SHARE_DOMINANCE)
        & (enriched["count_rows"] >= enriched["cat_q995_cnt"])
        & (enriched["daily_ots"] >= enriched["cat_q99_ots"])
    )
    solo_rule = (
        (enriched["n_resp"] <= 2)
        & (enriched["share"] >= SHARE_SOLO)
        & (enriched["count_rows"] >= MIN_COUNT_ROWS_SOLO)
        & (enriched["daily_ots"] >= enriched["cat_q99_ots"] * 0.7)
    )

    rules = {
        "day_zscore": day_rule,
        "historical_zscore": hist_rule,
        "dominant_share": dominance_rule,
        "solo_extreme": solo_rule,
    }

    flagged = enriched[day_rule | hist_rule | dominance_rule | solo_rule].copy()
    if flagged.empty:
        empty_anomalies = pd.DataFrame(columns=["SubjectID", "researchdate"])
        empty_reasons = pd.DataFrame(
            columns=[
                "SubjectID", "researchdate", "BrandID", "Brand", CATEGORY_COL,
                "daily_ots", "score", "threshold", "reason",
            ]
        )
        return empty_anomalies, empty_reasons

    reason_rows = []
    for name, rule in rules.items():
        subset = flagged[rule.reindex(flagged.index, fill_value=False)]
        for _, row in subset.iterrows():
            if name == "day_zscore":
                score = row["z_day"]
                threshold = Z_DAY_THRESHOLD
                reason = (
                    f"Robust log-OTS z-score {score:.2f} v brand-day "
                    f"({row[CATEGORY_COL]}, {row['Brand']}, {row['researchdate'].date()})"
                )
            elif name == "historical_zscore":
                score = row["z_hist"]
                threshold = Z_HIST_THRESHOLD
                reason = (
                    f"Otklonenie ot log-istorii po brendu: z={score:.2f}, "
                    f"daily_ots={row['daily_ots']:.1f}"
                )
            elif name == "dominant_share":
                score = row["share"]
                threshold = SHARE_DOMINANCE
                reason = (
                    f"Dolya v OTS brenda za den {score:.1%}, count_rows={int(row['count_rows'])}"
                )
            else:
                score = row["daily_ots"]
                threshold = row["cat_q99_ots"] * 0.7
                reason = (
                    f"Ekstremalnaya aktivnost pri maloy vyborke: "
                    f"daily_ots={row['daily_ots']:.1f}, share={row['share']:.1%}"
                )

            reason_rows.append(
                {
                    "SubjectID": row["SubjectID"],
                    "researchdate": row["researchdate"].date(),
                    "BrandID": row["BrandID"],
                    "Brand": row["Brand"],
                    CATEGORY_COL: row[CATEGORY_COL],
                    "daily_ots": round(row["daily_ots"], 3),
                    "score": round(float(score), 4),
                    "threshold": threshold,
                    "reason": reason,
                }
            )

    reasons = pd.DataFrame(reason_rows).drop_duplicates(
        subset=["SubjectID", "researchdate", "BrandID", CATEGORY_COL, "reason"]
    )
    anomalies = (
        reasons[["SubjectID", "researchdate"]]
        .drop_duplicates()
        .sort_values(["researchdate", "SubjectID"])
        .reset_index(drop=True)
    )
    return anomalies, reasons.sort_values(["researchdate", "SubjectID", "Brand"]).reset_index(drop=True)


def apply_anomalies(df: pd.DataFrame, anomalies: pd.DataFrame) -> pd.DataFrame:
    if anomalies.empty:
        return df.copy()
    keys = anomalies.copy()
    keys["researchdate"] = pd.to_datetime(keys["researchdate"])
    flagged = keys.assign(_flag=1)
    cleaned = df.merge(flagged, on=["SubjectID", "researchdate"], how="left")
    return cleaned[cleaned["_flag"].isna()].drop(columns="_flag")


def daily_total_ots(df: pd.DataFrame) -> pd.Series:
    return df.groupby("researchdate")["Weight"].sum()


def category_ots(df: pd.DataFrame) -> pd.Series:
    return df.groupby(CATEGORY_COL)["Weight"].sum()


def plot_total_ots_before_after(df: pd.DataFrame, cleaned: pd.DataFrame, output_path: Path) -> None:
    before = daily_total_ots(df)
    after = daily_total_ots(cleaned)
    dates = before.index.sort_values()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dates, before.reindex(dates), label="Do ochistki", marker="o", linewidth=1.5)
    ax.plot(dates, after.reindex(dates), label="Posle ochistki", marker="o", linewidth=1.5)
    ax.set_title("Obshchiy OTS po dnyam do i posle udaleniya anomaliy")
    ax.set_xlabel("researchdate")
    ax.set_ylabel("Sum Weight (OTS)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_category_ots_change(df: pd.DataFrame, cleaned: pd.DataFrame, output_path: Path) -> None:
    before = category_ots(df)
    after = category_ots(cleaned)
    change_pct = ((after - before) / before.replace(0, np.nan) * 100).fillna(0).sort_values()

    fig, ax = plt.subplots(figsize=(12, max(4, len(change_pct) * 0.25)))
    ax.barh(change_pct.index.astype(str), change_pct.values, color="#4C72B0")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Izmenenie OTS po CategoryDelivery, %")
    ax.set_xlabel("Izmenenie OTS, %")
    ax.set_ylabel(CATEGORY_COL)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_daily_anomaly_count(anomalies: pd.DataFrame, output_path: Path) -> None:
    counts = (
        pd.to_datetime(anomalies["researchdate"]).value_counts().sort_index()
        if not anomalies.empty
        else pd.Series(dtype=int)
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(counts.index, counts.values, width=0.8, color="#DD8452")
    ax.set_title("Kolichestvo anomalnyh respondentov po dnyam")
    ax.set_xlabel("researchdate")
    ax.set_ylabel("Respondentov")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_before_after_by_column(
    df: pd.DataFrame,
    cleaned: pd.DataFrame,
    column: str,
    output_path: Path,
    top_n: int = 15,
) -> None:
    before = df.groupby(column)["Weight"].sum().sort_values(ascending=False).head(top_n)
    after = cleaned.groupby(column)["Weight"].sum().reindex(before.index).fillna(0)

    x = np.arange(len(before))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width / 2, before.values, width, label="Do")
    ax.bar(x + width / 2, after.values, width, label="Posle")
    ax.set_xticks(x)
    ax.set_xticklabels(before.index.astype(str), rotation=45, ha="right")
    ax.set_title(f"OTS do/posle po {column}")
    ax.set_ylabel("Sum Weight")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def export_query_table(df: pd.DataFrame, subject_id: int, researchdate: str, output_path: Path) -> pd.DataFrame:
    day = pd.to_datetime(researchdate)
    subset = df[(df["SubjectID"] == subject_id) & (df["researchdate"] == day)][
        ["SubjectID", "researchdate", "QueryText", "Brand", "BrandID", CATEGORY_COL, "ResourceName", "Weight"]
    ]
    subset.to_csv(output_path, index=False)
    return subset


def plot_brand_ots_before_after(
    df: pd.DataFrame,
    cleaned: pd.DataFrame,
    brand_id: str,
    category: str,
    output_path: Path,
) -> None:
    def brand_day_ots(data: pd.DataFrame) -> pd.Series:
        mask = (data["BrandID"] == brand_id) & (data[CATEGORY_COL] == category)
        return data.loc[mask].groupby("researchdate")["Weight"].sum()

    before = brand_day_ots(df)
    after = brand_day_ots(cleaned)
    dates = before.index.sort_values()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dates, before.reindex(dates, fill_value=0), label="Do", marker="o")
    ax.plot(dates, after.reindex(dates, fill_value=0), label="Posle", marker="o")
    ax.set_title(f"OTS po dnyam: BrandID={brand_id}, {CATEGORY_COL}={category}")
    ax.set_xlabel("researchdate")
    ax.set_ylabel("Weight")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_analytics(
    df: pd.DataFrame,
    cleaned: pd.DataFrame,
    anomalies: pd.DataFrame,
    output_dir: Path,
    run_optional: bool = False,
) -> None:
    if not run_optional:
        return

    analytics_dir = output_dir / "analytics"
    analytics_dir.mkdir(parents=True, exist_ok=True)

    for col in DEMO_COLS:
        if col in df.columns:
            plot_before_after_by_column(df, cleaned, col, analytics_dir / f"demo_{col}.png")

    for col in RESOURCE_COLS:
        if col in df.columns:
            plot_before_after_by_column(df, cleaned, col, analytics_dir / f"resource_{col}.png", top_n=10)

    for col in CATEGORY_LEVEL_COLS:
        if col in df.columns:
            plot_before_after_by_column(df, cleaned, col, analytics_dir / f"category_{col}.png", top_n=12)

    if not anomalies.empty:
        sample = anomalies.iloc[0]
        export_query_table(
            df,
            int(sample["SubjectID"]),
            str(sample["researchdate"]),
            analytics_dir / "sample_queries.csv",
        )
        sample_rows = df[
            (df["SubjectID"] == sample["SubjectID"])
            & (df["researchdate"] == pd.to_datetime(sample["researchdate"]))
        ]
        if not sample_rows.empty:
            plot_brand_ots_before_after(
                df,
                cleaned,
                sample_rows.iloc[0]["BrandID"],
                sample_rows.iloc[0][CATEGORY_COL],
                analytics_dir / "sample_brand_ots.png",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="SoS anomalous respondent detection")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data_train",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
    )
    parser.add_argument(
        "--analytics",
        action="store_true",
        help="Build extra analytics plots in output/analytics/",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(args.data_dir)
    agg = compute_daily_ots(df)
    enriched = enrich_with_scores(agg)
    anomalies, reasons = detect_anomalies(enriched)
    cleaned = apply_anomalies(df, anomalies)

    anomalies.to_csv(output_dir / "anomalies.csv", index=False)
    reasons.to_csv(output_dir / "anomaly_reasons.csv", index=False)

    plot_total_ots_before_after(df, cleaned, plots_dir / "total_ots_before_after.png")
    plot_category_ots_change(df, cleaned, plots_dir / "category_ots_change.png")
    plot_daily_anomaly_count(anomalies, plots_dir / "daily_anomaly_count.png")
    run_analytics(df, cleaned, anomalies, output_dir, run_optional=args.analytics)

    print(f"Done. Anomaly subject-days: {len(anomalies)}")
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
