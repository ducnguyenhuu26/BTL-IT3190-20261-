"""Reproduce three compact Green Taxi experiments for the coursework report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from scripts.compare_tlc_models import fit_lgb, predict_lgb, simple_corrected, tabular
from scripts.freeze_tlc_final_model import LOCK, verify
from scripts.run_tlc_green_forecast import PANEL, ROOT, base_log, score, sha256
from src.tlc_green_data import make_features

LATER = ROOT / "data/processed/tlc_green_incremental/2026-09/daily_2026_through_september.csv.gz"
TABLES = ROOT / "reports/tables"
FIGURES = ROOT / "reports/figures"
PERIODS = {"2025": ("2025-01-01", "2026-01-01"),
           "2026-01_08": ("2026-01-01", "2026-09-01"),
           "2026-09": ("2026-09-01", "2026-10-01")}


def add(rows: list[dict], frame: pd.DataFrame, prediction: np.ndarray,
        model: str, scenario: str) -> None:
    for period, (start, stop) in PERIODS.items():
        mask = ((frame.date >= start) & (frame.date < stop)).to_numpy()
        rows.append({"scenario": scenario, "model": model, "period": period,
                     **score(frame.iloc[np.flatnonzero(mask)], np.maximum(0, prediction[mask]))})


def monthly_stats(frame: pd.DataFrame, prediction: np.ndarray, model: str,
                  scenario: str) -> list[dict]:
    work = frame[["date", "zone", "pickups"]].copy()
    work["prediction_log"] = np.maximum(0, prediction)
    work["month"] = work.date.dt.to_period("M").astype(str)
    rows = []
    for month, part in work.groupby("month", sort=True):
        zone_scores = part.groupby("zone", observed=True).apply(
            lambda zone: np.sqrt(np.mean((np.log1p(zone.pickups.to_numpy(float)) -
                                          zone.prediction_log.to_numpy(float)) ** 2)),
            include_groups=False).to_numpy(float)
        rows.append({"scenario": scenario, "model": model, "month": month,
                     "zones": len(zone_scores), "zone_mean_rmsle": float(zone_scores.mean()),
                     "zone_std_rmsle": float(zone_scores.std(ddof=1))})
    return rows


def daily_rolling_stats(frame: pd.DataFrame, prediction: np.ndarray, model: str,
                        scenario: str) -> pd.DataFrame:
    work = frame[["date", "zone", "pickups"]].copy()
    work["squared_log_error"] = (
        np.log1p(work.pickups.to_numpy(float)) - np.maximum(0, prediction)) ** 2
    work = work.sort_values(["zone", "date"])
    work["zone_rolling_rmsle"] = work.groupby("zone", observed=True)["squared_log_error"].transform(
        lambda errors: np.sqrt(errors.rolling(7, min_periods=7).mean()))
    by_date = work.groupby("date").zone_rolling_rmsle.agg(["mean", "std", "count"]).reset_index()
    by_date = by_date[by_date["count"] == 12].copy()
    by_date["scenario"] = scenario
    by_date["model"] = model
    return by_date.rename(columns={"mean": "zone_mean_rmsle", "std": "zone_std_rmsle"})


def plot_rolling(daily: pd.DataFrame, scenario: str, models: list[str],
                 title: str, filename: str) -> None:
    palette = ["#c43c39", "#2878b5", "#e89728", "#258d65", "#7659a8", "#59636e"]
    panels = [("2025-01", "2025-06", "2025 · Jan–Jun", "2025_h1"),
              ("2025-07", "2025-12", "2025 · Jul–Dec", "2025_h2"),
              ("2026-01", "2026-09", "2026 · Jan–Sep", "2026_jan_sep")]
    short_labels = {
        "Final: LightGBM + EWMA + lag7": "Final model",
        "Final: EWMA + lag7": "Final model",
        "Hist gradient boosting + EWMA + lag7": "HGB + EWMA + lag7",
        "Random forest + EWMA + lag7": "RF + EWMA + lag7",
        "Seasonal naive (lag 7)": "Seasonal naive",
        "LightGBM + EWMA": "LightGBM + EWMA",
    }
    view = daily[daily.scenario == scenario]
    for start, end, label, suffix in panels:
        fig, ax = plt.subplots(figsize=(5.6, 4.1))
        panel_start = pd.Timestamp(start + "-01")
        panel_end = pd.Timestamp(end + "-01") + pd.offsets.MonthEnd(0)
        upper = .45
        for i, name in enumerate(models):
            part = view[(view.model == name) & (view.date >= panel_start) &
                        (view.date <= panel_end)].sort_values("date")
            if part.empty:
                raise ValueError(f"Missing rolling series: {scenario}/{name}/{label}")
            x = (part.date - panel_start).dt.days.to_numpy()
            mean = part.zone_mean_rmsle.to_numpy(float)
            std = part.zone_std_rmsle.to_numpy(float)
            upper = max(upper, float(np.max(mean + std)) * 1.03)
            color = palette[i]
            ax.plot(x, mean, color=color, lw=1.8 if i == 0 else 1.15,
                    label=short_labels.get(name, name), zorder=3 if i == 0 else 2)
            ax.fill_between(x, np.maximum(0, mean - std), mean + std,
                            color=color, alpha=.05, linewidth=0)
        ax.set_title(label, fontweight="bold", fontsize=10, pad=8)
        months = pd.date_range(panel_start, panel_end, freq="MS")
        ax.set_xticks((months - panel_start).days, months.strftime("%b"), fontsize=8)
        ax.set_xlim(0, (panel_end - panel_start).days)
        ax.set_xlabel("Date", fontsize=9)
        ax.set_yscale("log")
        ax.set_ylim(.07, upper)
        ticks = [tick for tick in (.1, .2, .4, .8, 1.6) if tick < upper]
        ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.tick_params(axis="both", labelsize=8, length=2.5, colors="#31363c")
        ax.grid(axis="y", color="#d8dde3", linewidth=.55)
        ax.grid(axis="x", color="#d8dde3", linewidth=.55, linestyle="--")
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_linewidth(.7)
            spine.set_color("#555e68")
        ax.set_ylabel("7-day zone RMSLE (log scale)", fontsize=9)
        fig.suptitle(title, y=.975, fontweight="bold", fontsize=10)
        handles, legend_labels = ax.get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc="lower center", ncol=2,
                   frameon=False, bbox_to_anchor=(.5, .005), fontsize=7.4,
                   handlelength=1.8, columnspacing=1.0)
        fig.subplots_adjust(left=.14, right=.98, top=.81,
                            bottom=.31 if len(models) > 4 else .26)
        output = FIGURES / f"{Path(filename).stem}_{suffix}.png"
        fig.savefig(output, dpi=220, facecolor="white")
        plt.close(fig)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    verify()
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    quality = json.loads((PANEL.parent / "quality_audit.json").read_text(encoding="utf-8"))
    later_quality = json.loads((LATER.parent / "quality_audit.json").read_text(encoding="utf-8"))
    if sha256(PANEL) != quality["panel_sha256"] or sha256(LATER) != later_quality["combined_panel_sha256"]:
        raise ValueError("Panel hash mismatch")
    panel = pd.concat([pd.read_csv(PANEL, parse_dates=["date"]),
                       pd.read_csv(LATER, parse_dates=["date"])], ignore_index=True)
    frame = make_features(panel)
    frame["zone"] = pd.Categorical(frame.zone, categories=sorted(lock["zones_selected_from_2023"]))
    train = frame[frame.date < "2025-01-01"].copy()
    future = frame[frame.date >= "2025-01-01"].copy()
    x_train, x_future = tabular(train, future)
    y_train = np.log1p(train.pickups)
    base = base_log(lgb.Booster(model_file=str(ROOT / lock["model_path"])), future)
    naive = np.log1p(future.lag7.to_numpy(float))
    corrected = simple_corrected(future, base, "ewma", .02)
    final = .75 * corrected + .25 * naive
    monthly_rows: list[dict] = []
    daily_rows: list[pd.DataFrame] = []

    baseline_rows: list[dict] = []
    add(baseline_rows, future, naive, "Seasonal naive (lag 7)", "baseline")
    add(baseline_rows, future, base, "LightGBM", "baseline")
    add(baseline_rows, future, final, "Final: LightGBM + EWMA + lag7", "baseline")
    for name, prediction in (("Seasonal naive (lag 7)", naive), ("LightGBM", base),
                             ("Final: LightGBM + EWMA + lag7", final)):
        monthly_rows.extend(monthly_stats(future, prediction, name, "baseline"))
        daily_rows.append(daily_rolling_stats(future, prediction, name, "baseline"))
    estimators = {
        "Ridge (linear)": Ridge(alpha=100),
        "kNN (k=15)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=15)),
        "SVR (RBF)": make_pipeline(StandardScaler(), SVR(C=10, epsilon=.1)),
        "CART regression tree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=30, random_state=42),
        "Random forest": RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=10, random_state=42, n_jobs=1),
        "Extra trees": ExtraTreesRegressor(n_estimators=100, max_depth=12, min_samples_leaf=10, random_state=42, n_jobs=1),
        "Hist gradient boosting": HistGradientBoostingRegressor(max_iter=300, max_leaf_nodes=15,
            learning_rate=.04, min_samples_leaf=30, early_stopping=False, random_state=42),
    }
    for name, estimator in estimators.items():
        estimator.fit(x_train, y_train)
        prediction = np.maximum(0, estimator.predict(x_future))
        add(baseline_rows, future, prediction, name, "baseline")
        monthly_rows.extend(monthly_stats(future, prediction, name, "baseline"))
        daily_rows.append(daily_rolling_stats(future, prediction, name, "baseline"))
        if name in {"Random forest", "Extra trees", "Hist gradient boosting"}:
            adjusted = simple_corrected(future, prediction, "ewma", .02)
            combined = .75 * adjusted + .25 * naive
            combined_name = name + " + EWMA + lag7"
            add(baseline_rows, future, combined, combined_name, "baseline")
            monthly_rows.extend(monthly_stats(future, combined, combined_name, "baseline"))
            daily_rows.append(daily_rolling_stats(future, combined, combined_name, "baseline"))
    baseline_table = pd.DataFrame(baseline_rows)

    ablation_rows: list[dict] = []
    for name, prediction in {
        "LightGBM": base, "LightGBM + EWMA": corrected,
        "LightGBM + lag7": .75 * base + .25 * naive,
        "Final: EWMA + lag7": final,
    }.items():
        add(ablation_rows, future, prediction, name, "ablation")
        monthly_rows.extend(monthly_stats(future, prediction, name, "ablation"))
        daily_rows.append(daily_rolling_stats(future, prediction, name, "ablation"))
    ablation_table = pd.DataFrame(ablation_rows)

    cutoff_rows: list[dict] = []
    params = {"n_estimators": 300, "num_leaves": 15, "min_child_samples": 15}
    for until, stop in (("2023-12", "2024-01-01"), ("2024-06", "2024-07-01"),
                        ("2024-12", "2025-01-01")):
        model = fit_lgb(frame[frame.date < stop].copy(), **params)
        prediction = predict_lgb(model, future)
        monthly_rows.extend(monthly_stats(future, prediction, until, "cutoff"))
        daily_rows.append(daily_rolling_stats(future, prediction, until, "cutoff"))
        for period, (start, end) in PERIODS.items():
            mask = ((future.date >= start) & (future.date < end)).to_numpy()
            cutoff_rows.append({"train_until": until, "period": period,
                **score(future.iloc[np.flatnonzero(mask)], prediction[mask])})
    cutoff_table = pd.DataFrame(cutoff_rows)

    grid = pd.read_csv(ROOT / "results/tlc_architecture_selection/base_grid.csv")
    settings = [(100, 7, 30), (300, 15, 15), (300, 31, 30), (600, 31, 15)]
    sensitivity = pd.concat([grid[(grid.n_estimators == trees) & (grid.num_leaves == leaves) &
                                  (grid.min_child_samples == minimum)]
                             for trees, leaves, minimum in settings], ignore_index=True)
    if len(sensitivity) != len(settings):
        raise ValueError("Missing prespecified hyperparameter rows")
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    baseline_table.to_csv(TABLES / "tlc_green_course_baselines.csv", index=False)
    ablation_table.to_csv(TABLES / "tlc_green_course_ablation.csv", index=False)
    cutoff_table.to_csv(TABLES / "tlc_green_course_train_cutoff.csv", index=False)
    sensitivity.to_csv(TABLES / "tlc_green_course_hyperparameters.csv", index=False)
    monthly_table = pd.DataFrame(monthly_rows)
    monthly_table.to_csv(TABLES / "tlc_green_course_monthly_std.csv", index=False)
    daily_table = pd.concat(daily_rows, ignore_index=True)
    plot_rolling(daily_table, "baseline", ["Final: LightGBM + EWMA + lag7", "LightGBM",
        "Hist gradient boosting + EWMA + lag7", "Random forest + EWMA + lag7",
        "SVR (RBF)", "Seasonal naive (lag 7)"],
        "Method comparison · 7-day rolling error", "tlc_green_course_baselines.png")
    plot_rolling(daily_table, "ablation", ["Final: EWMA + lag7", "LightGBM + EWMA",
        "LightGBM", "LightGBM + lag7"],
        "Frozen architecture ablation · 7-day rolling error", "tlc_green_course_ablation.png")
    plot_rolling(daily_table, "cutoff", ["2024-12", "2024-06", "2023-12"],
        "Training cutoff · 7-day rolling error",
        "tlc_green_course_train_cutoff.png")
    print("Saved 5 tables and 9 standalone figures")
    print(baseline_table[baseline_table.period == "2025"].sort_values("rmsle").to_string(index=False))


if __name__ == "__main__":
    main()
