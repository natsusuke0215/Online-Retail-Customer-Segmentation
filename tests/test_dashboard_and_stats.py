"""Unit tests for dashboard data helpers and statistical bootstrap helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from retail_segmentation.dashboard_data import (  # noqa: E402
    load_phase_bundle,
    lookup_customer,
    simulate_budget_policies,
)


def _build_synthetic_repo(tmp_path: Path) -> Path:
    phase = "development"
    phase_dir = tmp_path / "data_cleaned" / "temporal" / phase
    out_dir = tmp_path / "data_cleaned" / "temporal" / "outcomes"
    pred_dir = tmp_path / "models" / "outputs" / phase
    rep_dir = tmp_path / "reports" / "temporal" / phase
    tab_dir = tmp_path / "reports" / "tables"
    for p in (phase_dir, out_dir, pred_dir, rep_dir, tab_dir):
        p.mkdir(parents=True, exist_ok=True)

    ids = [str(1000 + i) for i in range(10)]
    pd.DataFrame({
        "CustomerID": ids,
        "Recency": [1, 2, 3, 10, 20, 30, 50, 80, 100, 150],
        "Frequency": [10, 9, 8, 5, 3, 2, 1, 1, 1, 1],
        "Monetary": [5000, 4000, 3000, 1000, 500, 300, 100, 80, 50, 20],
        "LineCount": [20] * 10,
        "PrimaryCountry": ["United Kingdom"] * 10,
    }).to_csv(phase_dir / "rfm_customers.csv", index=False)

    pd.DataFrame({
        "CustomerID": ids,
        "Recency_scaled": np.linspace(-1.5, 1.5, 10),
        "Frequency_scaled": np.linspace(1.5, -1.5, 10),
        "Monetary_scaled": np.linspace(1.5, -1.5, 10),
    }).to_csv(phase_dir / "rfm_model_features.csv", index=False)

    pd.DataFrame({
        "CustomerID": ids,
        "repurchased_in_90d": [1, 1, 1, 1, 0, 1, 0, 0, 0, 0],
        "future_invoices": [3, 2, 2, 1, 0, 1, 0, 0, 0, 0],
        "future_revenue": [1000.0, 500.0, 300.0, 100.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.0],
    }).to_csv(out_dir / f"{phase}.csv", index=False)

    for model_name, labels in [
        ("kmeans", ["0", "0", "0", "1", "1", "1", "2", "2", "3", "3"]),
        ("agglomerative", ["0", "0", "1", "1", "1", "2", "2", "3", "3", "3"]),
        ("dbscan", ["-1", "0", "0", "0", "1", "1", "1", "-1", "-1", "-1"]),
        ("gmm", ["0", "0", "0", "1", "1", "2", "2", "3", "3", "3"]),
    ]:
        pd.DataFrame({"CustomerID": ids, "cluster": labels}).to_csv(pred_dir / f"{model_name}.csv", index=False)

    pd.DataFrame({
        "CustomerID": ids,
        "cluster": [0, 0, 0, 1, 1, 2, 2, 3, 3, 3],
        "Prob_Cluster_0": [0.95, 0.9, 0.8, 0.1, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0],
        "Prob_Cluster_1": [0.05, 0.1, 0.2, 0.8, 0.85, 0.1, 0.1, 0.0, 0.0, 0.0],
        "Prob_Cluster_2": [0.0, 0.0, 0.0, 0.1, 0.1, 0.8, 0.8, 0.1, 0.1, 0.0],
        "Prob_Cluster_3": [0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.9, 0.9, 1.0],
        "max_prob": [0.95, 0.9, 0.8, 0.8, 0.85, 0.8, 0.8, 0.9, 0.9, 1.0],
        "entropy": [0.2] * 10,
    }).to_csv(tab_dir / f"gmm_probabilities_{phase}.csv", index=False)

    return tmp_path


def test_dashboard_bundle_lookup_and_simulation(tmp_path: Path) -> None:
    root = _build_synthetic_repo(tmp_path)
    bundle = load_phase_bundle(root, "development")
    assert len(bundle["customers"]) == 10
    assert {"PCA1", "PCA2", "dbscan_vip_aware_cluster"} <= set(bundle["customers"].columns)

    vip = lookup_customer(bundle, "1000")
    assert vip is not None
    assert vip["dbscan_vip_aware"] == "VIP_NOISE"
    assert abs(sum(vip["gmm_probs"].values()) - 1.0) < 1e-6

    sim = simulate_budget_policies(bundle, 0.20)
    assert len(sim) == 7  # 2 baselines + 4 models + dbscan_vip_aware
    assert (sim["selected_customers"] == 2).all()
