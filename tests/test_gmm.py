"""Unit tests for the temporal-compliant GMM segmentation pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import gmm  # noqa: E402
from retail_segmentation.evaluation import compare_model_outputs  # noqa: E402

CENTERS = np.array([[-2.0, 2.0, 2.0], [0.0, 0.0, 0.0], [2.0, -2.0, -2.0]])


def blobs(n_samples: int = 300) -> np.ndarray:
    X, _ = make_blobs(n_samples=n_samples, centers=CENTERS, cluster_std=0.35, random_state=42)
    return X


def test_search_gmm_k_returns_finite_bic_and_metrics() -> None:
    X = blobs()
    result = gmm.search_gmm_k(X, (2, 3, 4), with_stability=False)
    assert result["k"].tolist() == [2, 3, 4]
    assert result["converged"].all()
    assert np.isfinite(result[["bic", "aic", "silhouette", "davies_bouldin", "calinski_harabasz"]]).all().all()
    assert result.loc[result["k"].eq(3), "silhouette"].iloc[0] == result["silhouette"].max()


def test_choose_gmm_k_ignores_collapsed_components() -> None:
    df = pd.DataFrame({
        "k": [3, 4, 5],
        "bic": [1500.0, 1200.0, 900.0],
        "silhouette": [0.35, 0.34, 0.25],
        "min_cluster_share": [0.25, 0.14, 0.002],
        "converged": [True, True, True],
    })
    chosen, reason = gmm.choose_gmm_k(df)
    assert chosen == 4
    assert "k=4" in reason


def test_relabel_gmm_syncs_labels_and_soft_probabilities() -> None:
    X = blobs()
    first = second = None
    for seed in (0, 7):
        model, labels, probs, _ = gmm.fit_gmm(X, 3, random_state=seed)
        relabeled, reordered_probs, means = gmm.relabel_gmm_by_value(model.means_, labels, probs)
        score = -means[:, 0] + means[:, 1] + means[:, 2]
        assert np.all(np.diff(score) < 0)
        assert np.allclose(reordered_probs.sum(axis=1), 1.0)
        assert np.array_equal(relabeled, np.argmax(reordered_probs, axis=1))
        if first is None:
            first = relabeled
        else:
            second = relabeled
    assert np.array_equal(first, second)


def test_export_gmm_outputs_matches_team_contract(tmp_path: Path) -> None:
    X = blobs(60)
    ids = pd.Series([str(1000 + i) for i in range(len(X))], dtype="string")
    model, raw_labels, raw_probs, runtime = gmm.fit_gmm(X, 3)
    labels, probs, _ = gmm.relabel_gmm_by_value(model.means_, raw_labels, raw_probs)

    csv_path, json_path, prob_path = gmm.export_gmm_outputs(
        tmp_path / "outputs",
        tmp_path / "tables",
        "development",
        ids,
        labels,
        probs,
        runtime,
        gmm.gmm_parameters(3),
        {"bic": float(model.bic(X))},
        {"chosen_k": 3},
    )
    exported = pd.read_csv(csv_path, dtype={"CustomerID": "string"})
    assert list(exported.columns) == ["CustomerID", "cluster"]
    assert exported["CustomerID"].tolist() == ids.tolist()
    prob_df = pd.read_csv(prob_path, dtype={"CustomerID": "string"})
    assert np.allclose(prob_df[["Prob_Cluster_0", "Prob_Cluster_1", "Prob_Cluster_2"]].sum(axis=1), 1.0, atol=1e-4)
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    assert meta["parameters"]["n_components"] == 3
    assert meta["runtime_seconds"] >= 0

    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({"CustomerID": ids, **dict(zip(gmm.FEATURE_COLUMNS, X.T))}).to_csv(
        data / "rfm_model_features.csv", index=False
    )
    pd.DataFrame({
        "CustomerID": ids,
        "Recency": np.arange(1, len(X) + 1),
        "Frequency": np.ones(len(X), dtype=int),
        "Monetary": np.linspace(10, 100, len(X)),
    }).to_csv(data / "rfm_customers.csv", index=False)
    scores, _ = compare_model_outputs(
        data / "rfm_model_features.csv",
        data / "rfm_customers.csv",
        tmp_path / "outputs" / "development",
        tmp_path / "reports",
    )
    assert scores.loc[0, "model"] == "gmm"
    assert scores.loc[0, "n_clusters"] == 3
    assert scores.loc[0, "status"] == "ok"
