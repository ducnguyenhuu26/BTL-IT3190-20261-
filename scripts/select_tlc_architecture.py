"""Select a Green Taxi architecture using 2024 only and audit later periods."""
from __future__ import annotations

import argparse
from itertools import product
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor

from scripts.compare_tlc_models import corrected, fit_lgb, predict_lgb, simple_corrected, tabular
from scripts.run_tlc_green_forecast import PANEL, PROCESSED, ROOT, score, sha256
from src.online_gaussian_bias import KalmanParams
from src.tlc_green_data import make_features

OUT = ROOT / "results/tlc_architecture_selection"


def metrics(frame: pd.DataFrame, prediction: np.ndarray, mask: np.ndarray) -> dict:
    return score(frame.iloc[np.flatnonzero(mask)], np.maximum(0, prediction[mask]))


def paired_block_intervals(frame: pd.DataFrame, candidate: np.ndarray,
                           reference: np.ndarray, mask: np.ndarray) -> dict:
    subset = frame.iloc[np.flatnonzero(mask)]
    first = subset.date.min()
    blocks = ((subset.date - first).dt.days // 28).to_numpy()
    groups = [np.flatnonzero(blocks == block) for block in np.unique(blocks)]
    actual = subset.pickups.to_numpy(float)
    a = np.maximum(0, candidate[mask])
    b = np.maximum(0, reference[mask])
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(2000):
        positions = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        z = np.log1p(actual[positions])
        rmsle = np.sqrt(np.mean((z - a[positions]) ** 2)) - np.sqrt(np.mean((z - b[positions]) ** 2))
        mae = np.mean(np.abs(actual[positions] - np.expm1(a[positions]))) - np.mean(
            np.abs(actual[positions] - np.expm1(b[positions])))
        differences.append((rmsle, mae))
    bounds = np.percentile(differences, [2.5, 97.5], axis=0)
    return {"rmsle_delta_95pct": bounds[:, 0].tolist(),
            "mae_delta_95pct": bounds[:, 1].tolist(), "blocks": len(groups)}


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    quality = json.loads((PROCESSED / "quality_audit.json").read_text(encoding="utf-8"))
    later_dir = ROOT / "data/processed/tlc_green_incremental/2026-09"
    later_quality = json.loads((later_dir / "quality_audit.json").read_text(encoding="utf-8"))
    later_panel = later_dir / "daily_2026_through_september.csv.gz"
    if sha256(PANEL) != quality["panel_sha256"] or sha256(later_panel) != later_quality["combined_panel_sha256"]:
        raise ValueError("Panel hash mismatch")
    panel = pd.concat([pd.read_csv(PANEL, parse_dates=["date"]),
                       pd.read_csv(later_panel, parse_dates=["date"])], ignore_index=True)
    frame = make_features(panel)
    frame["zone"] = pd.Categorical(frame.zone)
    train = frame[frame.date < "2024-01-01"].copy()
    future = frame[frame.date >= "2024-01-01"].copy()
    dates = future.date.to_numpy()
    masks = {
        "q1_24": (dates >= np.datetime64("2024-01-01")) & (dates < np.datetime64("2024-04-01")),
        "q2_24": (dates >= np.datetime64("2024-04-01")) & (dates < np.datetime64("2024-07-01")),
        "h2_24": (dates >= np.datetime64("2024-07-01")) & (dates < np.datetime64("2025-01-01")),
        "test25": (dates >= np.datetime64("2025-01-01")) & (dates < np.datetime64("2026-01-01")),
        "jan_aug26": (dates >= np.datetime64("2026-01-01")) & (dates < np.datetime64("2026-09-01")),
        "sep26": dates >= np.datetime64("2026-09-01"),
    }
    q1 = future.iloc[np.flatnonzero(masks["q1_24"])]
    grid = []
    for trees, leaves, min_leaf in product((100, 300, 600), (7, 15, 31), (15, 30)):
        params = {"n_estimators": trees, "num_leaves": leaves, "min_child_samples": min_leaf}
        model = fit_lgb(train, **params)
        train_pred = predict_lgb(model, train)
        q1_pred = predict_lgb(model, q1)
        grid.append({**params, "train_rmsle": score(train, train_pred)["rmsle"],
                     "q1_rmsle": score(q1, q1_pred)["rmsle"]})
    base_grid = pd.DataFrame(grid).sort_values(["q1_rmsle", "num_leaves", "n_estimators"])
    chosen_base = {key: int(base_grid.iloc[0][key]) for key in ("n_estimators", "num_leaves", "min_child_samples")}
    model = fit_lgb(train, **chosen_base)
    base = predict_lgb(model, future)

    candidates: dict[str, np.ndarray] = {"none": base}
    for rho, q, r in product((0.8, 0.98, 1.0), (0.0001, 0.001, 0.01), (0.01, 0.1, 1.0)):
        name = f"kalman_rho{rho}_q{q}_R{r}"
        candidates[name] = corrected(future, base, KalmanParams(rho, q, r))
    for alpha in (0.02, 0.05, 0.1, 0.2, 0.5):
        candidates[f"ewma_{alpha}"] = simple_corrected(future, base, "ewma", alpha)
    for days in (7, 28):
        candidates[f"residual_mean_{days}"] = simple_corrected(future, base, "rolling", days)
    correction_grid = pd.DataFrame([{"setting": name, **metrics(future, pred, masks["q2_24"])}
                                    for name, pred in candidates.items()]).sort_values(["rmsle", "setting"])
    chosen_correction = str(correction_grid.iloc[0].setting)
    corrected_pred = candidates[chosen_correction]
    naive7 = np.log1p(future.lag7.to_numpy(float))
    blend_grid = pd.DataFrame([{"weight_corrected": weight,
        **metrics(future, weight * corrected_pred + (1 - weight) * naive7, masks["q2_24"])}
        for weight in (0, 0.25, 0.5, 0.75, 1.0)]).sort_values("rmsle")
    chosen_weight = float(blend_grid.iloc[0].weight_corrected)
    ensemble = chosen_weight * corrected_pred + (1 - chosen_weight) * naive7

    original_base = predict_lgb(fit_lgb(train), future)
    predictions = {"lag1": np.log1p(future.lag1.to_numpy(float)),
        "lag7": naive7, "lag28": np.log1p(future.lag28.to_numpy(float)),
        "rolling7": np.log1p(future.roll7.to_numpy(float)),
        "rolling28": np.log1p(future.roll28.to_numpy(float)),
        "LightGBM_original31": original_base,
        "LightGBM_original_Kalman": corrected(future, original_base,
                                               KalmanParams(1.0, 0.0001, 0.1)),
        "LightGBM_original_EWMA": simple_corrected(future, original_base, "ewma", 0.05),
        "LightGBM_selected": base, "LightGBM_corrected": corrected_pred,
        "LightGBM_blend_lag7": ensemble}
    xtrain, xfuture = tabular(train, future)
    for name, estimator in {
        "Ridge": Ridge(alpha=100),
        "CART": DecisionTreeRegressor(max_depth=8, min_samples_leaf=30, random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=10, random_state=42, n_jobs=4),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=100, max_depth=12, min_samples_leaf=10, random_state=42, n_jobs=4),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=300, max_leaf_nodes=15, learning_rate=0.04,
                                                                min_samples_leaf=30, early_stopping=False, random_state=42),
    }.items():
        estimator.fit(xtrain, np.log1p(train.pickups))
        predictions[name] = estimator.predict(xfuture)
    for name in ("RandomForest", "ExtraTrees", "HistGradientBoosting", "LightGBM_original31"):
        control_base = np.maximum(0, predictions[name])
        control_corrected = simple_corrected(future, control_base, "ewma", 0.02)
        predictions[name + "_EWMA_blend"] = 0.75 * control_corrected + 0.25 * naive7
    predictions["LightGBM_original_Kalman_blend"] = (
        0.75 * predictions["LightGBM_original_Kalman"] + 0.25 * naive7)
    rows = [{"model": name, "period": period, **metrics(future, prediction, mask)}
            for name, prediction in predictions.items() for period, mask in masks.items()]
    # A later training cutoff: Q1-selected tree complexity is fixed, but fit uses H1/2024.
    # These variants are scored only after the new training cutoff.
    retrained = fit_lgb(frame[frame.date < "2024-07-01"].copy(), **chosen_base)
    after_h1 = future[future.date >= "2024-07-01"].copy()
    after_base = predict_lgb(retrained, after_h1)
    after_naive = np.log1p(after_h1.lag7.to_numpy(float))
    after_ewma = simple_corrected(after_h1, after_base, "ewma", 0.02)
    after_kalman = corrected(after_h1, after_base, KalmanParams(1.0, 0.0001, 0.1))
    after_predictions = {
        "LightGBM_retrained_H1": after_base,
        "LightGBM_retrained_H1_EWMA_blend": 0.75 * after_ewma + 0.25 * after_naive,
        "LightGBM_retrained_H1_Kalman_blend": 0.75 * after_kalman + 0.25 * after_naive,
    }
    after_dates = after_h1.date.to_numpy()
    for name, prediction in after_predictions.items():
        for period, lower, upper in (("h2_24", "2024-07-01", "2025-01-01"),
                                     ("test25", "2025-01-01", "2026-01-01"),
                                     ("jan_aug26", "2026-01-01", "2026-09-01"),
                                     ("sep26", "2026-09-01", "2026-10-01")):
            mask = (after_dates >= np.datetime64(lower)) & (after_dates < np.datetime64(upper))
            rows.append({"model": name, "period": period, **metrics(after_h1, prediction, mask)})
    full24_train = frame[frame.date < "2025-01-01"].copy()
    full24 = fit_lgb(full24_train, **chosen_base)
    after24 = future[future.date >= "2025-01-01"].copy()
    full_base = predict_lgb(full24, after24)
    full_naive = np.log1p(after24.lag7.to_numpy(float))
    full_ewma = simple_corrected(after24, full_base, "ewma", 0.02)
    full_kalman = corrected(after24, full_base, KalmanParams(1.0, 0.0001, 0.1))
    full_predictions = {
        "LightGBM_retrained_2024": full_base,
        "LightGBM_retrained_2024_EWMA_blend": 0.75 * full_ewma + 0.25 * full_naive,
        "LightGBM_retrained_2024_Kalman_blend": 0.75 * full_kalman + 0.25 * full_naive,
    }
    full_dates = after24.date.to_numpy()
    for name, prediction in full_predictions.items():
        for period, lower, upper in (("test25", "2025-01-01", "2026-01-01"),
                                     ("jan_aug26", "2026-01-01", "2026-09-01"),
                                     ("sep26", "2026-09-01", "2026-10-01")):
            mask = (full_dates >= np.datetime64(lower)) & (full_dates < np.datetime64(upper))
            rows.append({"model": name, "period": period, **metrics(after24, prediction, mask)})
    OUT.mkdir(parents=True, exist_ok=True)
    model_path = OUT / "selected_lightgbm.txt"
    model.booster_.save_model(str(model_path))
    refit_path = OUT / "selected_refit_through_2024.txt"
    full24.booster_.save_model(str(refit_path))
    base_grid.to_csv(OUT / "base_grid.csv", index=False)
    correction_grid.to_csv(OUT / "correction_grid.csv", index=False)
    blend_grid.to_csv(OUT / "blend_grid.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "comparison.csv", index=False)
    intervals = {period: {reference: paired_block_intervals(future, ensemble,
        predictions[reference], masks[period]) for reference in ("LightGBM_original_Kalman", "lag7")}
        for period in ("test25", "jan_aug26")}
    (OUT / "paired_intervals.json").write_text(json.dumps(intervals, indent=2), encoding="utf-8")
    after24_mask = future.date >= "2025-01-01"
    refit_intervals = {period: {reference: paired_block_intervals(after24,
        full_predictions["LightGBM_retrained_2024_EWMA_blend"],
        predictions[reference][after24_mask.to_numpy()], mask)
        for reference in ("LightGBM_original_Kalman_blend", "lag7")}
        for period, mask in {
            "test25": (after24.date < "2026-01-01").to_numpy(),
            "jan_aug26": ((after24.date >= "2026-01-01") & (after24.date < "2026-09-01")).to_numpy(),
        }.items()}
    (OUT / "refit_paired_intervals.json").write_text(json.dumps(refit_intervals, indent=2), encoding="utf-8")
    (OUT / "selection.json").write_text(json.dumps({"panel_sha256": sha256(PANEL),
        "later_panel_sha256": sha256(later_panel), "base_selected_on": "Q1/2024",
        "correction_selected_on": "Q2/2024", "blend_selected_on": "Q2/2024",
        "base": chosen_base, "correction": chosen_correction, "weight_corrected": chosen_weight,
        "selected_model_sha256": sha256(model_path),
        "refit_through_2024_model_sha256": sha256(refit_path),
        "refit_train_rmsle": score(full24_train, predict_lgb(full24, full24_train))["rmsle"],
        "final_candidate": "refit_through_2024 + ewma_0.02 + blend_0.75_lag7",
        "caveat": "Retrospective design: 2025 and 2026 scores had been observed before this experiment."}, indent=2), encoding="utf-8")
    print((OUT / "selection.json").read_text(encoding="utf-8"))
    print(table[table.period.isin(["h2_24", "test25", "jan_aug26", "sep26"])].pivot(
        index="model", columns="period", values="rmsle").round(4).to_string())


if __name__ == "__main__":
    main()
