"""Direction 1 analytics: RFM+ behavioral features & ablation, cohort cluster migration,
and cluster-specific market basket / gateway product mining (strictly past-only).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .evaluation import evaluate_labels
from .pipeline import FEATURE_COLUMNS, RFM_COLUMNS
from .temporal import SNAPSHOTS, SnapshotSpec, read_audited_transactions
from .temporal_evaluation import evaluate_cluster_priority, load_phase

RFM_PLUS_LOG_COLUMNS = [
    "Recency",
    "Frequency",
    "Monetary",
    "UniqueProducts",
    "AvgBasketSize",
    "UnitPriceMedian",
    "TenureDays",
    "PurchaseSpanDays",
]
RFM_PLUS_RATIO_COLUMNS = ["CancellationRate", "NonUKShare"]
RFM_PLUS_SCALED_COLUMNS = [f"{col}_scaled" for col in [*RFM_PLUS_LOG_COLUMNS, *RFM_PLUS_RATIO_COLUMNS]]


def build_rfm_plus_features(
    tx: pd.DataFrame,
    rfm: pd.DataFrame,
    snapshot_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute leak-free extended behavioral RFM+ features strictly before snapshot_date."""
    cutoff = pd.Timestamp(snapshot_date)
    past_all = tx.loc[tx["InvoiceDate"].lt(cutoff) & tx["CustomerID"].notna()].copy()
    past_valid = past_all.loc[past_all["included_in_rfm"]].copy()

    # Row-level cancellation stats across all non-missing CustomerID rows before cutoff
    cancel_agg = (
        past_all.groupby("CustomerID", sort=True)
        .agg(
            total_lines_past=("InvoiceNo", "size"),
            cancelled_lines=("is_cancellation", "sum"),
        )
        .reset_index()
    )
    cancel_agg["CancellationRate"] = (
        cancel_agg["cancelled_lines"] / cancel_agg["total_lines_past"].clip(lower=1)
    ).astype(float)

    past_valid["IsNonUK"] = past_valid["Country"].ne("United Kingdom").astype(float)
    valid_agg = (
        past_valid.groupby("CustomerID", sort=True)
        .agg(
            FirstPurchase=("InvoiceDate", "min"),
            UniqueProducts=("StockCode", "nunique"),
            TotalQuantity=("Quantity", "sum"),
            UnitPriceMedian=("UnitPrice", "median"),
            NonUKShare=("IsNonUK", "mean"),
        )
        .reset_index()
    )

    merged = (
        rfm[["CustomerID", "Recency", "Frequency", "Monetary", "LastPurchase", "LineCount", "PrimaryCountry"]]
        .merge(valid_agg, on="CustomerID", how="left", validate="one_to_one")
        .merge(cancel_agg[["CustomerID", "CancellationRate"]], on="CustomerID", how="left", validate="one_to_one")
    )
    merged["CancellationRate"] = merged["CancellationRate"].fillna(0.0).clip(0.0, 1.0)
    merged["AvgBasketSize"] = (merged["TotalQuantity"] / merged["Frequency"].clip(lower=1)).astype(float)
    first_dt = pd.to_datetime(merged["FirstPurchase"]).dt.normalize()
    last_dt = pd.to_datetime(merged["LastPurchase"]).dt.normalize()
    merged["TenureDays"] = (cutoff - first_dt).dt.days.clip(lower=1).astype(float)
    merged["PurchaseSpanDays"] = (last_dt - first_dt).dt.days.clip(lower=0).astype(float)

    # Standardize skewed positive features with log1p + StandardScaler, ratios with StandardScaler
    log_mat = np.log1p(merged[RFM_PLUS_LOG_COLUMNS].to_numpy(dtype=float))
    ratio_mat = merged[RFM_PLUS_RATIO_COLUMNS].to_numpy(dtype=float)
    raw_combined = np.hstack([log_mat, ratio_mat])
    scaler = StandardScaler()
    scaled_mat = scaler.fit_transform(raw_combined)

    scaled_df = pd.DataFrame(scaled_mat, columns=RFM_PLUS_SCALED_COLUMNS)
    scaled_df.insert(0, "CustomerID", merged["CustomerID"].to_numpy())
    raw_df = merged[
        [
            "CustomerID",
            *RFM_PLUS_LOG_COLUMNS,
            *RFM_PLUS_RATIO_COLUMNS,
            "PrimaryCountry",
        ]
    ].copy()
    return raw_df, scaled_df


def tune_10d_dbscan_eps(X_dev: np.ndarray, min_samples: int = 8) -> float:
    """Select clean macro eps for higher-dimensional RFM+ space on Development only."""
    nn = NearestNeighbors(n_neighbors=min_samples, metric="euclidean").fit(X_dev)
    dists, _ = nn.kneighbors(X_dev)
    k_dist = np.sort(dists[:, -1])
    candidates = sorted({round(float(np.percentile(k_dist, q)), 2) for q in (70, 75, 80, 85, 88, 90, 92, 95)})
    best_eps = candidates[-1]
    best_sil = -1.0
    for eps in candidates:
        labels = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean").fit_predict(X_dev)
        ev = evaluate_labels(X_dev, labels, model_name="dbscan_10d")
        if (
            ev["status"] == "ok"
            and 2 <= ev["n_clusters"] <= 8
            and 0.02 <= ev["noise_fraction"] <= 0.25
            and ev["silhouette"] > best_sil
        ):
            best_sil = float(ev["silhouette"])
            best_eps = float(eps)
    return best_eps


def run_rfm_plus_ablation(
    data_dir: Path,
    outputs_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare 3D RFM vs 10D RFM+ across K-Means, Agglomerative, DBSCAN, and GMM on Dev and Final."""
    tx = read_audited_transactions(data_dir / "transactions_clean.csv")

    # Determine 10D DBSCAN eps exclusively on Development (never peeking at Final)
    dev_rfm, _, _ = load_phase(data_dir, "development")
    _, dev_plus_scaled = build_rfm_plus_features(tx, dev_rfm, "2011-06-01")
    eps_10d = tune_10d_dbscan_eps(dev_plus_scaled[RFM_PLUS_SCALED_COLUMNS].to_numpy(dtype=float), min_samples=8)

    ablation_rows = []
    plus_labels_by_phase: dict[str, pd.DataFrame] = {}

    for spec in SNAPSHOTS:
        phase = spec.name
        rfm, feat3d, outcomes = load_phase(data_dir, phase)
        raw_plus, feat10d = build_rfm_plus_features(tx, rfm, spec.date)
        X10 = feat10d[RFM_PLUS_SCALED_COLUMNS].to_numpy(dtype=float)

        fitted_10d = {
            "kmeans": KMeans(n_clusters=4, init="k-means++", n_init=20, max_iter=300, random_state=42).fit_predict(X10),
            "agglomerative": AgglomerativeClustering(n_clusters=4, linkage="ward", metric="euclidean").fit_predict(X10),
            "dbscan": DBSCAN(eps=eps_10d, min_samples=8, metric="euclidean").fit_predict(X10),
            "gmm": GaussianMixture(
                n_components=4, covariance_type="full", n_init=10, reg_covar=1e-6, max_iter=300, random_state=42
            ).fit_predict(X10),
        }

        phase_df = raw_plus.copy()
        for model_name, labels_10d in fitted_10d.items():
            pred3d = pd.read_csv(
                outputs_dir / phase / f"{model_name}.csv", dtype={"CustomerID": "string", "cluster": "string"}
            )
            labels_3d = rfm[["CustomerID"]].merge(pred3d, on="CustomerID", validate="one_to_one")["cluster"].astype(int).to_numpy()
            X3 = feat3d[FEATURE_COLUMNS].to_numpy(dtype=float)

            for feature_set, X_mat, lbls in [("rfm_3d", X3, labels_3d), ("rfm_plus_10d", X10, labels_10d)]:
                ev = evaluate_labels(X_mat, lbls, model_name=f"{model_name}_{feature_set}")
                lbl_df = pd.DataFrame({"CustomerID": rfm["CustomerID"], "cluster": lbls.astype(str)})
                pol = evaluate_cluster_priority(rfm, outcomes, lbl_df, f"{model_name}_{feature_set}", 0.15)
                ari_vs_3d = 1.0 if feature_set == "rfm_3d" else float(adjusted_rand_score(labels_3d, labels_10d))

                # Also compute VIP-Aware DBSCAN share for completeness when model == dbscan
                vip_rev_pct = np.nan
                vip_rep_pct = np.nan
                if model_name == "dbscan":
                    q90_m = float(rfm["Monetary"].quantile(0.90))
                    vip_lbl = np.where((lbls == -1) & (rfm["Monetary"].to_numpy() >= q90_m) & (rfm["Frequency"].to_numpy() >= 5), "VIP_NOISE", lbls.astype(str))
                    pol_v = evaluate_cluster_priority(
                        rfm, outcomes, pd.DataFrame({"CustomerID": rfm["CustomerID"], "cluster": vip_lbl}), "db_vip", 0.15
                    )
                    vip_rep_pct = round(pol_v["selected_repurchase_rate"] * 100.0, 2)
                    vip_rev_pct = round(pol_v["future_revenue_share"] * 100.0, 2)

                ablation_rows.append({
                    "phase": phase,
                    "model": model_name,
                    "feature_set": feature_set,
                    "n_features": X_mat.shape[1],
                    "dbscan_eps_used": 0.45 if (model_name == "dbscan" and feature_set == "rfm_3d") else (eps_10d if model_name == "dbscan" else np.nan),
                    "n_clusters": ev["n_clusters"],
                    "noise_pct": round(ev["noise_fraction"] * 100.0, 2),
                    "silhouette": round(float(ev["silhouette"]), 4) if np.isfinite(ev["silhouette"]) else np.nan,
                    "davies_bouldin": round(float(ev["davies_bouldin"]), 4) if np.isfinite(ev["davies_bouldin"]) else np.nan,
                    "calinski_harabasz": round(float(ev["calinski_harabasz"]), 2) if np.isfinite(ev["calinski_harabasz"]) else np.nan,
                    "top15_repurchase_pct": round(pol["selected_repurchase_rate"] * 100.0, 2),
                    "top15_revenue_share_pct": round(pol["future_revenue_share"] * 100.0, 2),
                    "vip_aware_repurchase_pct": vip_rep_pct,
                    "vip_aware_revenue_share_pct": vip_rev_pct,
                    "ari_vs_rfm_3d": round(ari_vs_3d, 4),
                })

            phase_df[f"{model_name}_10d_cluster"] = labels_10d.astype(str)

        phase_df = phase_df.merge(outcomes, on="CustomerID", validate="one_to_one")
        plus_labels_by_phase[phase] = phase_df

    # Summarize RFM+ K-Means cluster profiles on Final for interpretability
    fin_df = plus_labels_by_phase["final"]
    prof_rows = []
    for cid, grp in fin_df.groupby("kmeans_10d_cluster", sort=True):
        prof_rows.append({
            "cluster": str(cid),
            "customers": int(len(grp)),
            "customer_share_pct": round(len(grp) / len(fin_df) * 100.0, 2),
            "recency_median": float(grp["Recency"].median()),
            "frequency_median": float(grp["Frequency"].median()),
            "monetary_median": round(float(grp["Monetary"].median()), 2),
            "unique_products_median": float(grp["UniqueProducts"].median()),
            "avg_basket_size_median": round(float(grp["AvgBasketSize"].median()), 2),
            "cancellation_rate_mean_pct": round(float(grp["CancellationRate"].mean() * 100.0), 2),
            "tenure_days_median": float(grp["TenureDays"].median()),
            "non_uk_pct": round(float(grp["NonUKShare"].gt(0).mean() * 100.0), 2),
            "repurchase_90d_pct": round(float(grp["repurchased_in_90d"].mean() * 100.0), 2),
            "future_revenue_share_pct": round(float(grp["future_revenue"].sum() / fin_df["future_revenue"].sum() * 100.0), 2),
        })

    return pd.DataFrame(ablation_rows), pd.DataFrame(prof_rows), plus_labels_by_phase


def _semantic_segment_map(rfm: pd.DataFrame, labels: pd.Series) -> dict[str, str]:
    """Assign value-ranked segment names consistently across Development and Final."""
    tmp = rfm[["CustomerID", "Recency", "Frequency", "Monetary"]].copy()
    tmp["cluster"] = labels.astype(str).to_numpy()
    non_noise = tmp.loc[tmp["cluster"] != "-1"]
    stats = (
        non_noise.groupby("cluster")
        .agg(
            monetary_median=("Monetary", "median"),
            frequency_median=("Frequency", "median"),
            recency_median=("Recency", "median"),
        )
        .reset_index()
        .sort_values(["monetary_median", "frequency_median", "recency_median"], ascending=[False, False, True])
    )
    tier_names = ["1. VIP / Champions", "2. Trung thành / Tiềm năng", "3. Tần suất vừa / Cần nuôi dưỡng", "4. Ngủ đông / Nguy cơ rời bỏ"]
    mapping = {}
    for rank, (_, row) in enumerate(stats.iterrows()):
        mapping[str(row["cluster"])] = tier_names[rank] if rank < len(tier_names) else f"Cụm {row['cluster']}"
    if (tmp["cluster"] == "-1").any():
        mapping["-1"] = "Noise (-1: Ngoại lệ mật độ thưa)"
    return mapping


def compute_cluster_migration(data_dir: Path, outputs_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Track customer transitions from Development (pre-Jun) to Final (pre-Sep) across models."""
    dev_rfm, _, dev_out = load_phase(data_dir, "development")
    fin_rfm, _, fin_out = load_phase(data_dir, "final")

    flow_rows = []
    cohort_rows = []

    for model_name in ["kmeans", "agglomerative", "dbscan", "gmm"]:
        dev_pred = pd.read_csv(outputs_dir / "development" / f"{model_name}.csv", dtype={"CustomerID": "string", "cluster": "string"})
        fin_pred = pd.read_csv(outputs_dir / "final" / f"{model_name}.csv", dtype={"CustomerID": "string", "cluster": "string"})

        dev_map = _semantic_segment_map(dev_rfm, dev_rfm[["CustomerID"]].merge(dev_pred, on="CustomerID")["cluster"])
        fin_map = _semantic_segment_map(fin_rfm, fin_rfm[["CustomerID"]].merge(fin_pred, on="CustomerID")["cluster"])

        dev_labeled = dev_pred.rename(columns={"cluster": "dev_cluster"})
        dev_labeled["dev_segment"] = dev_labeled["dev_cluster"].map(dev_map)

        fin_labeled = fin_pred.rename(columns={"cluster": "fin_cluster"})
        fin_labeled["fin_segment"] = fin_labeled["fin_cluster"].map(fin_map)

        joined = fin_labeled.merge(dev_labeled, on="CustomerID", how="left").merge(
            fin_out[["CustomerID", "repurchased_in_90d", "future_revenue"]], on="CustomerID", validate="one_to_one"
        )
        joined["dev_segment"] = joined["dev_segment"].fillna("0. Khách mới (sau 2011-06-01)")
        joined["is_returning_cohort"] = joined["dev_cluster"].notna()

        if model_name == "kmeans":
            cohort_rows.append(joined)

        grouped = (
            joined.groupby(["dev_segment", "fin_segment", "is_returning_cohort"], dropna=False)
            .agg(
                customers=("CustomerID", "size"),
                final_repurchase_rate=("repurchased_in_90d", "mean"),
                final_future_revenue=("future_revenue", "sum"),
            )
            .reset_index()
        )
        dev_totals = grouped.groupby("dev_segment")["customers"].transform("sum")
        grouped["transition_share_from_source_pct"] = (grouped["customers"] / dev_totals * 100.0).round(2)
        grouped["final_repurchase_rate_pct"] = (grouped["final_repurchase_rate"] * 100.0).round(2)
        grouped["final_future_revenue"] = grouped["final_future_revenue"].round(2)
        grouped.insert(0, "model", model_name)
        flow_rows.append(grouped)

    return pd.concat(flow_rows, ignore_index=True), cohort_rows[0]


def mine_cluster_market_baskets(
    data_dir: Path,
    outputs_dir: Path,
    *,
    phase: str = "final",
    min_pair_invoices: int = 8,
    min_lift: float = 1.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Mine top products, pairwise association rules per K-Means cluster (+ DBSCAN Noise), and F=1 gateway products."""
    tx = read_audited_transactions(data_dir / "transactions_clean.csv")
    spec = next(s for s in SNAPSHOTS if s.name == phase)
    cutoff = pd.Timestamp(spec.date)

    rfm, _, outcomes = load_phase(data_dir, phase)
    km_pred = pd.read_csv(outputs_dir / phase / "kmeans.csv", dtype={"CustomerID": "string", "cluster": "string"})
    db_pred = pd.read_csv(outputs_dir / phase / "dbscan.csv", dtype={"CustomerID": "string", "cluster": "string"})

    km_map = _semantic_segment_map(rfm, rfm[["CustomerID"]].merge(km_pred, on="CustomerID")["cluster"])
    km_pred["segment"] = km_pred["cluster"].map(km_map)

    past_valid = tx.loc[tx["included_in_rfm"] & tx["InvoiceDate"].lt(cutoff)].copy()
    past_valid = past_valid.loc[past_valid["CustomerID"].isin(set(rfm["CustomerID"]))].copy()

    # Canonical clean description per StockCode (most frequent)
    desc_lookup = (
        past_valid.dropna(subset=["Description"])
        .groupby(["StockCode", "Description"])
        .size()
        .reset_index(name="n")
        .sort_values(["StockCode", "n"], ascending=[True, False])
        .drop_duplicates("StockCode")
        .set_index("StockCode")["Description"]
        .to_dict()
    )

    past_km = past_valid.merge(km_pred[["CustomerID", "cluster", "segment"]], on="CustomerID", validate="many_to_one")
    past_db_noise = past_valid.merge(
        db_pred.loc[db_pred["cluster"] == "-1", ["CustomerID"]], on="CustomerID", how="inner"
    )
    past_db_noise["cluster"] = "-1"
    past_db_noise["segment"] = "DBSCAN Noise (-1: Ngoại lệ / B2B)"

    combined_groups = [("kmeans", seg, grp) for seg, grp in past_km.groupby("segment", sort=True)]
    combined_groups.append(("dbscan_noise", "DBSCAN Noise (-1: Ngoại lệ / B2B)", past_db_noise))

    top_product_rows = []
    rule_rows = []

    for source_tag, seg_name, grp in combined_groups:
        n_invoices = int(grp["InvoiceNo"].nunique())
        if n_invoices == 0:
            continue

        # Top products per segment
        prod_stats = (
            grp.groupby("StockCode")
            .agg(
                invoices=("InvoiceNo", "nunique"),
                total_qty=("Quantity", "sum"),
                total_revenue=("Amount", "sum"),
            )
            .reset_index()
            .sort_values(["invoices", "total_revenue"], ascending=[False, False])
        )
        seg_total_rev = float(grp["Amount"].sum())
        for rank, (_, pr) in enumerate(prod_stats.head(10).iterrows(), start=1):
            code = str(pr["StockCode"])
            top_product_rows.append({
                "source": source_tag,
                "segment": seg_name,
                "rank": rank,
                "StockCode": code,
                "Description": desc_lookup.get(code, code),
                "cluster_invoices": n_invoices,
                "item_invoices": int(pr["invoices"]),
                "support_pct": round(float(pr["invoices"] / n_invoices * 100.0), 2),
                "total_qty": int(pr["total_qty"]),
                "revenue_gbp": round(float(pr["total_revenue"]), 2),
                "revenue_share_pct": round(float(pr["total_revenue"] / seg_total_rev * 100.0), 2) if seg_total_rev > 0 else 0.0,
            })

        # Pairwise association rules via sparse invoice-item incidence matrix
        inv_items = grp[["InvoiceNo", "StockCode"]].drop_duplicates()
        top_codes = prod_stats.loc[prod_stats["invoices"] >= min_pair_invoices, "StockCode"].tolist()
        inv_items = inv_items.loc[inv_items["StockCode"].isin(top_codes)]
        if inv_items.empty or len(top_codes) < 2:
            continue
        inv_cat = pd.Categorical(inv_items["InvoiceNo"])
        item_cat = pd.Categorical(inv_items["StockCode"])
        mat = sparse.csr_matrix(
            (np.ones(len(inv_items), dtype=np.int32), (inv_cat.codes, item_cat.codes)),
            shape=(len(inv_cat.categories), len(item_cat.categories)),
        )
        cooc = (mat.T @ mat).tocoo()
        item_counts = np.asarray(mat.sum(axis=0)).ravel()
        codes_arr = np.asarray(item_cat.categories)

        candidates = []
        for i, j, cnt in zip(cooc.row, cooc.col, cooc.data):
            if i == j or cnt < min_pair_invoices:
                continue
            sup_ab = float(cnt / n_invoices)
            sup_a = float(item_counts[i] / n_invoices)
            sup_b = float(item_counts[j] / n_invoices)
            conf = float(cnt / item_counts[i])
            lift = float(conf / sup_b) if sup_b > 0 else 0.0
            if lift >= min_lift and conf >= 0.20:
                code_a = str(codes_arr[i])
                code_b = str(codes_arr[j])
                candidates.append({
                    "source": source_tag,
                    "segment": seg_name,
                    "antecedent_code": code_a,
                    "antecedent_desc": desc_lookup.get(code_a, code_a),
                    "consequent_code": code_b,
                    "consequent_desc": desc_lookup.get(code_b, code_b),
                    "cooccurrence_invoices": int(cnt),
                    "support_pct": round(sup_ab * 100.0, 2),
                    "confidence_pct": round(conf * 100.0, 2),
                    "lift": round(lift, 2),
                })
        if candidates:
            cand_df = pd.DataFrame(candidates).sort_values(["lift", "confidence_pct", "cooccurrence_invoices"], ascending=[False, False, False]).head(12)
            rule_rows.append(cand_df)

    # Gateway product analysis for single-purchase (F=1) customers: who came back in 90d?
    f1_ids = set(rfm.loc[rfm["Frequency"] == 1, "CustomerID"])
    f1_tx = past_valid.loc[past_valid["CustomerID"].isin(f1_ids), ["CustomerID", "StockCode", "Amount"]].drop_duplicates(subset=["CustomerID", "StockCode"])
    f1_joined = f1_tx.merge(outcomes[["CustomerID", "repurchased_in_90d"]], on="CustomerID", validate="many_to_one")
    baseline_f1_rep = float(outcomes.loc[outcomes["CustomerID"].isin(f1_ids), "repurchased_in_90d"].mean())

    gw = (
        f1_joined.groupby("StockCode")
        .agg(
            f1_buyers=("CustomerID", "nunique"),
            repurchased_buyers=("repurchased_in_90d", "sum"),
        )
        .reset_index()
    )
    gw = gw.loc[gw["f1_buyers"] >= 20].copy()
    gw["repurchase_rate_90d_pct"] = (gw["repurchased_buyers"] / gw["f1_buyers"] * 100.0).round(2)
    gw["lift_vs_f1_avg"] = (gw["repurchased_buyers"] / gw["f1_buyers"] / baseline_f1_rep).round(2)
    gw["baseline_f1_repurchase_pct"] = round(baseline_f1_rep * 100.0, 2)
    gw["Description"] = gw["StockCode"].map(lambda c: desc_lookup.get(str(c), str(c)))
    gw = gw.sort_values(["repurchase_rate_90d_pct", "f1_buyers"], ascending=[False, False]).head(15)

    rules_df = pd.concat(rule_rows, ignore_index=True) if rule_rows else pd.DataFrame()
    return pd.DataFrame(top_product_rows), rules_df, gw
