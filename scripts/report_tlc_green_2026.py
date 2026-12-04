"""Audit and summarize the frozen Green Taxi confirmation predictions."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.collect_tlc_green import ROOT, sha256
from scripts.confirm_tlc_green_2026 import (CONFIG, LOCK, NEW_PANEL, OUT,
                                            PROCESSED, PROTOCOL, RAW, checked_frame)


def metrics(group: pd.DataFrame, name: str) -> dict[str, float]:
    actual = group.actual.to_numpy(float)
    predicted = group[name].to_numpy(float)
    return {"rmsle": float(np.sqrt(np.mean((np.log1p(actual)-np.log1p(predicted))**2))),
            "mae": float(np.mean(np.abs(actual-predicted)))}


def main() -> None:
    marker = json.loads((OUT / "confirmation_started.json").read_text(encoding="utf-8"))
    if (marker["selection_lock_sha256"] != sha256(LOCK) or
            marker["confirmation_config_sha256"] != sha256(CONFIG) or
            marker["protocol_sha256"] != sha256(PROTOCOL) or
            marker["new_panel_sha256"] != sha256(NEW_PANEL)):
        raise ValueError("Frozen confirmation inputs changed after evaluation")
    quality = json.loads((PROCESSED / "quality_audit.json").read_text(encoding="utf-8"))
    if sha256(RAW / "manifest.json") != quality["manifest_sha256"]:
        raise ValueError("2026 raw manifest changed")
    frame, _ = checked_frame()
    pred = pd.read_csv(OUT / "predictions.csv.gz", parse_dates=["date"])
    if (not pred.date.reset_index(drop=True).equals(frame.date.reset_index(drop=True)) or
            not np.array_equal(pred.zone.to_numpy(int), frame.zone.to_numpy(int)) or
            not np.array_equal(pred.actual.to_numpy(int), frame.pickups.to_numpy(int))):
        raise ValueError("Predictions do not align with the collected 2026 panel")
    saved = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    for name in ("seasonal_naive", "LightGBM", "LightGBM_Kalman"):
        observed = metrics(pred, name)
        for key, value in observed.items():
            if not np.isclose(value, saved[name][key], atol=1e-12):
                raise ValueError(f"Saved metric mismatch: {name}.{key}")
    rows = []
    for month, group in pred.groupby(pred.date.dt.to_period("M"), sort=True):
        rows.append({"month": str(month), "zone_days": len(group),
                     "pickup_total": int(group.actual.sum()),
                     **{f"{model}_{metric}": value for model in
                        ("seasonal_naive", "LightGBM", "LightGBM_Kalman")
                        for metric, value in metrics(group, model).items()}})
    monthly = pd.DataFrame(rows)
    monthly.to_csv(OUT / "monthly_metrics.csv", index=False)
    zones = []
    lookup = pd.read_csv(ROOT / "provenance/tlc_taxi_zone_lookup.csv")
    for zone, group in pred.groupby("zone", sort=True):
        info = lookup.loc[lookup.LocationID == zone].iloc[0]
        zones.append({"zone_id": int(zone), "borough": info.Borough, "zone": info.Zone,
                      "pickup_total": int(group.actual.sum()),
                      **{f"{model}_{metric}": value for model in
                         ("seasonal_naive", "LightGBM", "LightGBM_Kalman")
                         for metric, value in metrics(group, model).items()}})
    zone_table = pd.DataFrame(zones)
    zone_table.to_csv(OUT / "zone_metrics.csv", index=False)
    z = np.log1p(pred.actual.to_numpy(float))
    naive_log = np.log1p(pred.seasonal_naive.to_numpy(float))
    base = np.log1p(pred.LightGBM.to_numpy(float))
    selected = np.log1p(pred.LightGBM_Kalman.to_numpy(float))
    e, d = z-base, selected-base
    block = ((pred.date-pred.date.min()).dt.days // 28).to_numpy(int)
    n_blocks = int(block.max()) + 1
    count = np.bincount(block, minlength=n_blocks)
    base_sq = np.bincount(block, weights=e*e, minlength=n_blocks)
    naive_sq = np.bincount(block, weights=(z-naive_log)**2, minlength=n_blocks)
    selected_sq = np.bincount(block, weights=(e-d)**2, minlength=n_blocks)
    rng = np.random.default_rng(42)
    draws = rng.integers(0, n_blocks, size=(2000, n_blocks))
    n = count[draws].sum(axis=1)
    delta = np.sqrt(selected_sq[draws].sum(axis=1)/n)-np.sqrt(base_sq[draws].sum(axis=1)/n)
    delta_naive = np.sqrt(selected_sq[draws].sum(axis=1)/n)-np.sqrt(naive_sq[draws].sum(axis=1)/n)
    summary = {"n": len(pred), "date_start": str(pred.date.min().date()),
               "date_end": str(pred.date.max().date()),
               "kalman_vs_lightgbm_delta_rmsle": float(np.sqrt(np.mean((e-d)**2))-np.sqrt(np.mean(e*e))),
               "kalman_vs_lightgbm_ci95": [float(np.quantile(delta, .025)), float(np.quantile(delta, .975))],
               "kalman_vs_naive_delta_rmsle": float(np.sqrt(np.mean((e-d)**2))-np.sqrt(np.mean((z-naive_log)**2))),
               "kalman_vs_naive_ci95": [float(np.quantile(delta_naive, .025)), float(np.quantile(delta_naive, .975))],
               "bootstrap_blocks": n_blocks, "bootstrap_block_days": 28, "bootstrap_reps": 2000,
               "improved_months_vs_lightgbm": int((monthly.LightGBM_Kalman_rmsle < monthly.LightGBM_rmsle).sum()),
               "improved_zones_vs_lightgbm": int((zone_table.LightGBM_Kalman_rmsle < zone_table.LightGBM_rmsle).sum()),
               "improved_months_vs_naive": int((monthly.LightGBM_Kalman_rmsle < monthly.seasonal_naive_rmsle).sum()),
               "improved_zones_vs_naive": int((zone_table.LightGBM_Kalman_rmsle < zone_table.seasonal_naive_rmsle).sum()),
               "risk_identity": {"correction_energy": float(np.mean(d*d)),
                                 "twice_alignment": float(2*np.mean(e*d)),
                                 "delta_mse_log": float(np.mean((e-d)**2)-np.mean(e*e))}}
    (OUT / "report_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    x = np.arange(len(monthly))
    for name, label in (("seasonal_naive", "Same weekday last week"),
                        ("LightGBM", "LightGBM"),
                        ("LightGBM_Kalman", "LightGBM + Kalman")):
        axes[0].plot(x, monthly[f"{name}_rmsle"], marker="o", label=label)
    axes[0].set(xticks=x, xticklabels=monthly.month, ylabel="RMSLE",
                title="Frozen model on new 2026 Green Taxi months")
    axes[0].legend()
    axes[1].scatter(zone_table.LightGBM_rmsle, zone_table.LightGBM_Kalman_rmsle)
    limit = max(zone_table.LightGBM_rmsle.max(), zone_table.LightGBM_Kalman_rmsle.max())
    axes[1].plot([0, limit], [0, limit], color="black", linewidth=1)
    axes[1].set(xlabel="LightGBM RMSLE", ylabel="LightGBM + Kalman RMSLE",
                title="2026 confirmation by pickup zone")
    fig.tight_layout()
    fig.savefig(OUT / "monthly_and_zone_metrics.png", dpi=140)
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
