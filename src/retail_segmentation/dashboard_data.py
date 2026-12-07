"""Data loading, customer lookup, and policy simulation helpers for the Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .pipeline import FEATURE_COLUMNS
from .temporal_evaluation import evaluate_cluster_priority, evaluate_simple_rules, load_phase

MODELS = ["kmeans", "agglomerative", "dbscan", "gmm"]


def load_phase_bundle(root: Path, phase: str) -> dict:
    """Load RFM, scaled features, 90d outcomes, all 4 model labels, and saved temporal reports."""
    data_dir = root / "data_cleaned"
    outputs_dir = root / "models" / "outputs" / phase
    reports_dir = root / "reports" / "temporal" / phase
    tables_dir = root / "reports" / "tables"

    rfm, feat, outcomes = load_phase(data_dir, phase)
    df = rfm.merge(feat, on="CustomerID", validate="one_to_one").merge(
        outcomes, on="CustomerID", validate="one_to_one"
    )

    # Fit 2D PCA on standardized past RFM features for interactive visualization
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)
    df["PCA1"] = X_pca[:, 0]
    df["PCA2"] = X_pca[:, 1]

    metadata = {}
    for model_name in MODELS:
        pred_path = outputs_dir / f"{model_name}.csv"
        if pred_path.exists():
            pred = pd.read_csv(pred_path, dtype={"CustomerID": "string", "cluster": "string"})
            pred = pred.rename(columns={"cluster": f"{model_name}_cluster"})
            df = df.merge(pred, on="CustomerID", validate="one_to_one")
        meta_path = outputs_dir / f"{model_name}.json"
        if meta_path.exists():
            metadata[model_name] = json.loads(meta_path.read_text(encoding="utf-8"))

    # Add VIP-aware DBSCAN partition tag (past-only rule)
    if "dbscan_cluster" in df.columns:
        q90_m = float(df["Monetary"].quantile(0.90))
        df["dbscan_vip_aware_cluster"] = np.where(
            (df["dbscan_cluster"] == "-1") & (df["Monetary"] >= q90_m) & (df["Frequency"] >= 5),
            "VIP_NOISE",
            df["dbscan_cluster"],
        )

    # Merge GMM soft posterior probabilities if available
    gmm_prob_path = tables_dir / f"gmm_probabilities_{phase}.csv"
    if gmm_prob_path.exists():
        gmm_probs = pd.read_csv(gmm_prob_path, dtype={"CustomerID": "string"})
        prob_cols = [c for c in gmm_probs.columns if c.startswith("Prob_Cluster_") or c in {"max_prob", "entropy"}]
        df = df.merge(gmm_probs[["CustomerID", *prob_cols]], on="CustomerID", validate="one_to_one")

    optional_tables = {}
    for name, fname in [
        ("model_comparison", "model_comparison.csv"),
        ("policy_comparison", "cluster_policy_comparison.csv"),
        ("future_profiles", "future_cluster_profiles.csv"),
        ("cluster_profiles", "cluster_profiles.csv"),
        ("bootstrap_ci", "bootstrap_ci_comparison.csv"),
        ("bootstrap_summary", "bootstrap_rule_summary.csv"),
        ("sensitivity_ari", "sensitivity_ari.csv"),
        ("cross_model_ari", "cross_model_ari.csv"),
    ]:
        fpath = reports_dir / fname
        if fpath.exists():
            optional_tables[name] = pd.read_csv(fpath)

    direction1_tables = {}
    temporal_root = root / "reports" / "temporal"
    for name, fname in [
        ("ablation", "direction1_rfm_plus_ablation.csv"),
        ("rfm_plus_profiles", "direction1_rfm_plus_profiles_final.csv"),
        ("migration", "direction1_cluster_migration.csv"),
        ("top_products", "direction1_cluster_top_products.csv"),
        ("association_rules", "direction1_cluster_association_rules.csv"),
        ("gateway_products", "direction1_gateway_products_f1.csv"),
    ]:
        fpath = temporal_root / fname
        if fpath.exists():
            direction1_tables[name] = pd.read_csv(fpath)

    return {
        "phase": phase,
        "customers": df,
        "rfm": rfm,
        "features": feat,
        "outcomes": outcomes,
        "pca_variance_ratio": pca.explained_variance_ratio_,
        "metadata": metadata,
        "tables": optional_tables,
        "direction1": direction1_tables,
    }


def simulate_budget_policies(
    bundle: dict,
    capacity_fraction: float,
) -> pd.DataFrame:
    """Evaluate all baselines and model cluster-priority rules at any chosen capacity fraction."""
    rfm = bundle["rfm"]
    outcomes = bundle["outcomes"]
    df = bundle["customers"]

    rows = evaluate_simple_rules(rfm, outcomes, capacity_fraction=capacity_fraction).to_dict("records")
    for model_name in MODELS:
        col = f"{model_name}_cluster"
        if col in df.columns:
            labels_df = df[["CustomerID", col]].rename(columns={col: "cluster"})
            rows.append(
                evaluate_cluster_priority(rfm, outcomes, labels_df, model_name, capacity_fraction=capacity_fraction)
            )
    if "dbscan_vip_aware_cluster" in df.columns:
        vip_df = df[["CustomerID", "dbscan_vip_aware_cluster"]].rename(columns={"dbscan_vip_aware_cluster": "cluster"})
        rows.append(
            evaluate_cluster_priority(rfm, outcomes, vip_df, "dbscan_vip_aware", capacity_fraction=capacity_fraction)
        )
    return pd.DataFrame(rows)


def lookup_customer(bundle: dict, customer_id: str) -> dict | None:
    """Return all past RFM features, 90d outcomes, and 4-model assignments for one CustomerID."""
    df = bundle["customers"]
    match = df.loc[df["CustomerID"] == str(customer_id)]
    if match.empty:
        return None
    row = match.iloc[0]
    clusters = {m: str(row[f"{m}_cluster"]) for m in MODELS if f"{m}_cluster" in row}
    probs = {k: float(row[k]) for k in row.index if str(k).startswith("Prob_Cluster_")}
    return {
        "CustomerID": str(row["CustomerID"]),
        "Recency": float(row["Recency"]),
        "Frequency": int(row["Frequency"]),
        "Monetary": float(row["Monetary"]),
        "LineCount": int(row["LineCount"]),
        "PrimaryCountry": str(row["PrimaryCountry"]),
        "repurchased_in_90d": int(row["repurchased_in_90d"]),
        "future_invoices": int(row["future_invoices"]),
        "future_revenue": float(row["future_revenue"]),
        "clusters": clusters,
        "dbscan_vip_aware": str(row["dbscan_vip_aware_cluster"]) if "dbscan_vip_aware_cluster" in row else None,
        "gmm_probs": probs,
        "gmm_max_prob": float(row["max_prob"]) if "max_prob" in row and pd.notna(row["max_prob"]) else None,
        "gmm_entropy": float(row["entropy"]) if "entropy" in row and pd.notna(row["entropy"]) else None,
    }
