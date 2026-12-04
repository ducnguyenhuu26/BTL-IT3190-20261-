"""Retrospective Green Taxi model, parameter, and temporal-split comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from scripts.run_tlc_green_forecast import FEATURES, LOCK, MODEL, PANEL, PROCESSED, ROOT, base_log, sha256, score
from src.online_gaussian_bias import KalmanParams
from src.tlc_green_data import make_features

OUT = ROOT / "results/tlc_model_comparison"


def corrected(frame: pd.DataFrame, base: np.ndarray, params: KalmanParams) -> np.ndarray:
    output = np.empty(len(frame))
    targets = frame.pickups.to_numpy(float)
    zones = frame.zone.astype(int).to_numpy()
    states: dict[int, tuple[float, float]] = {}
    for _, positions in frame.groupby("date", sort=True).indices.items():
        priors = {}
        for index in positions:
            zone = int(zones[index])
            mean, variance = states.get(zone, (0.0, 0.0))
            prior_mean = params.rho * mean
            prior_var = params.rho ** 2 * variance + params.q
            priors[zone] = (prior_mean, prior_var)
            output[index] = max(0.0, base[index] + prior_mean)
        for index in positions:
            zone = int(zones[index])
            prior_mean, prior_var = priors[zone]
            gain = prior_var / (prior_var + params.observation_variance)
            residual = np.log1p(targets[index]) - base[index]
            states[zone] = (prior_mean + gain * (residual - prior_mean),
                            (1.0 - gain) * prior_var)
    return output


def simple_corrected(frame: pd.DataFrame, base: np.ndarray, method: str, value: float) -> np.ndarray:
    """Correct with only prior residuals; reset state at each evaluation period."""
    output = np.empty(len(frame))
    targets = frame.pickups.to_numpy(float)
    zones = frame.zone.astype(int).to_numpy()
    states: dict[int, float] = {}
    histories: dict[int, list[float]] = {}
    for _, positions in frame.groupby("date", sort=True).indices.items():
        pos = np.asarray(positions)
        # Form every zone forecast before any same-date label updates state.
        for index in pos:
            zone = int(zones[index])
            state = states.get(zone, 0.0)
            history = histories.get(zone, [])
            bias = state if method == "ewma" else float(np.mean(history[-int(value):])) if history else 0.0
            output[index] = max(0.0, base[index] + bias)
        for index in pos:
            zone = int(zones[index])
            residual = np.log1p(targets[index]) - base[index]
            if method == "ewma":
                states[zone] = (1.0 - value) * states.get(zone, 0.0) + value * residual
            histories.setdefault(zone, []).append(residual)
    return output


def fit_lgb(train: pd.DataFrame, **params) -> lgb.LGBMRegressor:
    config = dict(objective="regression", n_estimators=300, learning_rate=0.04,
                  num_leaves=31, min_child_samples=30, random_state=42, n_jobs=4,
                  verbosity=-1)
    config.update(params)
    model = lgb.LGBMRegressor(**config)
    model.fit(train[list(FEATURES)], np.log1p(train.pickups), categorical_feature=["zone"])
    return model


def predict_lgb(model: lgb.LGBMRegressor, frame: pd.DataFrame) -> np.ndarray:
    return np.maximum(0, model.predict(frame[list(FEATURES)]))


def tabular(train: pd.DataFrame, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric = [x for x in FEATURES if x != "zone"]
    medians = train[numeric].median()
    columns = sorted(train.zone.astype(int).unique())
    def convert(part: pd.DataFrame) -> pd.DataFrame:
        x = part[numeric].fillna(medians).reset_index(drop=True)
        for zone in columns:
            x[f"zone_{zone}"] = (part.zone.astype(int).to_numpy() == zone).astype(int)
        return x
    return convert(train), convert(frame)


def add(rows: list[dict], experiment: str, setting: str, period: str,
        frame: pd.DataFrame, prediction: np.ndarray) -> None:
    rows.append({"experiment": experiment, "setting": setting, "period": period,
                 **score(frame, np.maximum(0, prediction))})


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    quality = json.loads((PROCESSED / "quality_audit.json").read_text(encoding="utf-8"))
    if sha256(PANEL) != quality["panel_sha256"]:
        raise ValueError("Original daily panel hash changed")
    frame = make_features(pd.read_csv(PANEL, parse_dates=["date"]))
    frame["zone"] = pd.Categorical(frame.zone)
    parts = {
        "train23": frame[frame.date < "2024-01-01"].copy(),
        "q1_24": frame[(frame.date >= "2024-01-01") & (frame.date < "2024-04-01")].copy(),
        "q2_24": frame[(frame.date >= "2024-04-01") & (frame.date < "2024-07-01")].copy(),
        "h1_24": frame[(frame.date >= "2024-01-01") & (frame.date < "2024-07-01")].copy(),
        "h2_24": frame[(frame.date >= "2024-07-01") & (frame.date < "2025-01-01")].copy(),
        "test25": frame[frame.date >= "2025-01-01"].copy(),
    }
    rows: list[dict] = []
    train = parts["train23"]
    comparisons = {"h1_24": parts["h1_24"], "h2_24": parts["h2_24"], "test25": parts["test25"]}
    fixed = KalmanParams(rho=1, q=0.0001, observation_variance=0.1)
    base_model = fit_lgb(train)
    for period, part in comparisons.items():
        base = predict_lgb(base_model, part)
        add(rows, "methods", "seasonal_naive_lag7", period, part, np.log1p(part.lag7.to_numpy(float)))
        add(rows, "methods", "LightGBM", period, part, base)
        add(rows, "methods", "LightGBM_Kalman", period, part, corrected(part, base, fixed))
    for name, estimator in {
        "Ridge": Ridge(alpha=100),
        "CART": DecisionTreeRegressor(max_depth=8, min_samples_leaf=30, random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=12,
                                               min_samples_leaf=10, random_state=42, n_jobs=4),
    }.items():
        xtrain, _ = tabular(train, train)
        estimator.fit(xtrain, np.log1p(train.pickups))
        for period, part in comparisons.items():
            _, x = tabular(train, part)
            add(rows, "methods", name, period, part, estimator.predict(x))

    simple_candidates = [("ewma", alpha) for alpha in (0.05, 0.2, 0.5)] + [
        ("rolling", days) for days in (7, 28)]
    selection = parts["h1_24"]
    select_base = predict_lgb(base_model, selection)
    simple_choice = min(simple_candidates, key=lambda item: score(
        selection, simple_corrected(selection, select_base, *item))["rmsle"])
    for period, part in comparisons.items():
        base = predict_lgb(base_model, part)
        for method, value in simple_candidates:
            add(rows, "simple_correction_sensitivity", f"{method}={value}", period, part,
                simple_corrected(part, base, method, value))
        add(rows, "methods", f"LightGBM_{simple_choice[0]}_{simple_choice[1]}",
            period, part, simple_corrected(part, base, *simple_choice))

    # One-at-a-time sensitivity around the original LightGBM configuration.
    for key, values in {"n_estimators": [100, 300, 600],
                        "num_leaves": [7, 31, 63],
                        "min_child_samples": [15, 30, 60]}.items():
        for value in values:
            if value == {"n_estimators": 300, "num_leaves": 31, "min_child_samples": 30}[key]:
                continue
            model = fit_lgb(train, **{key: value})
            for period, part in comparisons.items():
                add(rows, "lightgbm_sensitivity", f"{key}={value}", period, part,
                    predict_lgb(model, part))
    for name, params in {
        "rho=0.8": KalmanParams(0.8, 0.0001, 0.1),
        "rho=0.98": KalmanParams(0.98, 0.0001, 0.1),
        "q=0.001": KalmanParams(1, 0.001, 0.1),
        "q=0.01": KalmanParams(1, 0.01, 0.1),
        "R=0.01": KalmanParams(1, 0.0001, 0.01),
        "R=1": KalmanParams(1, 0.0001, 1),
    }.items():
        for period, part in comparisons.items():
            base = predict_lgb(base_model, part)
            add(rows, "kalman_sensitivity", name, period, part, corrected(part, base, params))

    # Alternative chronological splits. All 2025 values are retrospective.
    split_specs = {
        "A_train23_selectH1": (parts["train23"], parts["h1_24"]),
        "B_train23_selectQ1": (parts["train23"], parts["q1_24"]),
        "C_train23H1_selectH2": (frame[frame.date < "2024-07-01"].copy(), parts["h2_24"]),
    }
    split_meta = {}
    candidates = [KalmanParams(rho, q, r) for rho in (0.8, 0.98, 1.0)
                  for q in (0.0001, 0.001, 0.01) for r in (0.01, 0.1, 1.0)]
    for split, (training, selection) in split_specs.items():
        model = fit_lgb(training)
        select_base = predict_lgb(model, selection)
        chosen = min(candidates, key=lambda p: score(selection, corrected(selection, select_base, p))["rmsle"])
        split_meta[split] = {"train_rows": len(training), "selection_rows": len(selection),
                             "chosen": vars(chosen)}
        for period, part in {"selection": selection, "test25": parts["test25"]}.items():
            base = predict_lgb(model, part)
            add(rows, "temporal_splits", split + ":LightGBM", period, part, base)
            add(rows, "temporal_splits", split + ":Kalman", period, part, corrected(part, base, chosen))
    new_dir = ROOT / "data/processed/tlc_green_incremental/2026-09"
    new_audit = json.loads((new_dir / "quality_audit.json").read_text(encoding="utf-8"))
    new_panel = new_dir / "daily_2026_through_september.csv.gz"
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if sha256(new_panel) != new_audit["combined_panel_sha256"] or sha256(MODEL) != lock["sha256"]["model"]:
        raise ValueError("Later panel or frozen model hash changed")
    later = make_features(pd.concat([pd.read_csv(PANEL, parse_dates=["date"]),
        pd.read_csv(new_panel, parse_dates=["date"])], ignore_index=True))
    later = later[later.date >= "2026-01-01"].copy()
    later["zone"] = pd.Categorical(later.zone, categories=sorted(new_audit["model_zones"]))
    later_base = base_log(lgb.Booster(model_file=str(MODEL)), later)
    later_kalman = corrected(later, later_base, KalmanParams(**lock["params"]))
    later_simple = simple_corrected(later, later_base, *simple_choice)
    for period, mask in {"jan_aug26": later.date < "2026-09-01",
                         "sep26": later.date >= "2026-09-01"}.items():
        for setting, prediction in [("LightGBM", later_base), ("Kalman", later_kalman),
                                    ("EWMA", later_simple)]:
            add(rows, "online_correction_2026", setting, period, later.loc[mask],
                prediction[mask.to_numpy()])
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "metrics.csv", index=False)
    (OUT / "design.json").write_text(json.dumps({"panel_sha256": sha256(PANEL),
        "metrics": ["RMSLE", "MAE"], "split_details": split_meta,
        "simple_correction_selected_on_h1_2024": {"method": simple_choice[0],
                                                   "value": simple_choice[1]},
        "note": "Retrospective robustness analysis; 2025 was previously observed."}, indent=2), encoding="utf-8")
    print(table[table.experiment.isin(["methods", "temporal_splits", "online_correction_2026"])].to_string(index=False))
    print(f"Saved {len(table)} metric rows to {OUT}")


if __name__ == "__main__":
    main()
