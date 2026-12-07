"""Statistical reliability (1,000-iteration Bootstrap 95% CI) and preprocessing/cleaning
ARI sensitivity analysis across K-Means, Agglomerative, DBSCAN, and GMM.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from retail_segmentation.pipeline import FEATURE_COLUMNS, RFM_COLUMNS, build_rfm  # noqa: E402
from retail_segmentation.temporal import SNAPSHOTS, SnapshotSpec, read_audited_transactions  # noqa: E402
from retail_segmentation.temporal_evaluation import (  # noqa: E402
    evaluate_cluster_priority,
    evaluate_simple_rules,
    load_phase,
)

MODEL_NAMES = ["kmeans", "agglomerative", "dbscan", "gmm"]
EVALUATED_POLICIES = ["kmeans", "agglomerative", "dbscan", "dbscan_vip_aware", "gmm"]
BASELINES = ["top_monetary", "rfm_score"]


def _rfm_order_values(df: pd.DataFrame) -> np.ndarray:
    """Return integer rank index sorting rows by Monetary desc, Frequency desc, Recency asc, CustomerID asc."""
    ordered = df.sort_values(
        ["Monetary", "Frequency", "Recency", "CustomerID"],
        ascending=[False, False, True, True],
        kind="stable",
    )
    rank = np.empty(len(df), dtype=int)
    rank[ordered.index.to_numpy()] = np.arange(len(df))
    return rank


def _select_by_cluster_priority_fast(
    labels_arr: np.ndarray,
    is_noise_arr: np.ndarray,
    monetary_arr: np.ndarray,
    freq_arr: np.ndarray,
    recency_arr: np.ndarray,
    global_rfm_rank: np.ndarray,
    repurchased_arr: np.ndarray,
    future_rev_arr: np.ndarray,
    n_select: int,
) -> tuple[float, float]:
    """Select top `n_select` customers from pre-indexed arrays via cluster median priority."""
    unique_clusters = np.unique(labels_arr)
    cluster_keys = []
    for cid in unique_clusters:
        mask = labels_arr == cid
        noise_flag = bool(is_noise_arr[mask][0])
        m_med = float(np.median(monetary_arr[mask]))
        f_med = float(np.median(freq_arr[mask]))
        r_med = float(np.median(recency_arr[mask]))
        cluster_keys.append((noise_flag, -m_med, -f_med, r_med, str(cid), cid))
    cluster_keys.sort(key=lambda t: t[:5])

    selected_indices = []
    remaining = n_select
    for _, _, _, _, _, cid in cluster_keys:
        members = np.flatnonzero(labels_arr == cid)
        if len(members) <= remaining:
            selected_indices.append(members)
            remaining -= len(members)
            if remaining == 0:
                break
        else:
            order = np.argsort(global_rfm_rank[members], kind="stable")
            selected_indices.append(members[order[:remaining]])
            remaining = 0
            break

    chosen = np.concatenate(selected_indices)
    total_rev = float(future_rev_arr.sum())
    rep_rate = float(repurchased_arr[chosen].mean())
    rev_share = float(future_rev_arr[chosen].sum()) / total_rev if total_rev > 0 else np.nan
    return rep_rate, rev_share


def _select_rfm_score_fast(
    rfm_df: pd.DataFrame,
    global_rfm_rank: np.ndarray,
    repurchased_arr: np.ndarray,
    future_rev_arr: np.ndarray,
    n_select: int,
) -> tuple[float, float]:
    """Evaluate RFM_score rule on a bootstrap sample."""
    n = len(rfm_df)
    r_rank = pd.Series(rfm_df["Recency"].to_numpy()).rank(method="average", pct=True).to_numpy()
    f_rank = pd.Series(rfm_df["Frequency"].to_numpy()).rank(method="average", pct=True).to_numpy()
    m_rank = pd.Series(rfm_df["Monetary"].to_numpy()).rank(method="average", pct=True).to_numpy()
    score = 6.0 - np.ceil(5.0 * r_rank) + np.ceil(5.0 * f_rank) + np.ceil(5.0 * m_rank)
    order = np.lexsort((global_rfm_rank, -score))
    chosen = order[:n_select]
    total_rev = float(future_rev_arr.sum())
    return (
        float(repurchased_arr[chosen].mean()),
        float(future_rev_arr[chosen].sum()) / total_rev if total_rev > 0 else np.nan,
    )


def run_bootstrap_ci(
    data_dir: Path,
    outputs_dir: Path,
    phase: str,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    capacity_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run paired customer-level bootstrap (n_boot iterations) comparing models vs baselines."""
    rfm, _, outcomes = load_phase(data_dir, phase)
    base = rfm[["CustomerID", "Recency", "Frequency", "Monetary"]].merge(
        outcomes[["CustomerID", "repurchased_in_90d", "future_revenue"]],
        on="CustomerID",
        validate="one_to_one",
    )

    label_cols: dict[str, np.ndarray] = {}
    noise_cols: dict[str, np.ndarray] = {}
    for model_name in MODEL_NAMES:
        pred = pd.read_csv(outputs_dir / phase / f"{model_name}.csv", dtype={"CustomerID": "string", "cluster": "string"})
        merged = base[["CustomerID"]].merge(pred, on="CustomerID", validate="one_to_one")
        lbl = merged["cluster"].astype(str).to_numpy()
        label_cols[model_name] = lbl
        noise_cols[model_name] = np.isin(lbl, ["-1", "-1.0"])

    # VIP-aware DBSCAN partition (past-only threshold computed inside each sample)
    db_lbl = label_cols["dbscan"]
    n_customers = len(base)
    n_select = max(1, int(round(n_customers * capacity_fraction)))

    rec_arr = base["Recency"].to_numpy(dtype=float)
    freq_arr = base["Frequency"].to_numpy(dtype=float)
    mon_arr = base["Monetary"].to_numpy(dtype=float)
    rep_arr = base["repurchased_in_90d"].to_numpy(dtype=float)
    rev_arr = base["future_revenue"].to_numpy(dtype=float)
    cid_arr = base["CustomerID"].astype(str).to_numpy()

    base_order_full = _rfm_order_values(base)
    order_top_mon_full = np.argsort(base_order_full, kind="stable")[:n_select]

    # Exact point estimates using canonical evaluator
    baseline_point_df = evaluate_simple_rules(rfm, outcomes, capacity_fraction).set_index("rule")
    point_estimates: dict[str, tuple[float, float]] = {
        rule: (
            float(baseline_point_df.loc[rule, "selected_repurchase_rate"]),
            float(baseline_point_df.loc[rule, "future_revenue_share"]),
        )
        for rule in BASELINES
    }
    for model_name in MODEL_NAMES:
        pred_df = pd.DataFrame({"CustomerID": base["CustomerID"], "cluster": label_cols[model_name]})
        res = evaluate_cluster_priority(rfm, outcomes, pred_df, model_name, capacity_fraction)
        point_estimates[model_name] = (res["selected_repurchase_rate"], res["future_revenue_share"])

    q90_full = float(np.quantile(mon_arr, 0.90))
    vip_lbl_full = np.where((db_lbl == "-1") & (mon_arr >= q90_full) & (freq_arr >= 5), "VIP_NOISE", db_lbl)
    vip_df_full = pd.DataFrame({"CustomerID": base["CustomerID"], "cluster": vip_lbl_full})
    res_vip = evaluate_cluster_priority(rfm, outcomes, vip_df_full, "dbscan_vip_aware", capacity_fraction)
    point_estimates["dbscan_vip_aware"] = (res_vip["selected_repurchase_rate"], res_vip["future_revenue_share"])

    all_rules = BASELINES + EVALUATED_POLICIES
    boot_rep = {rule: np.empty(n_boot, dtype=float) for rule in all_rules}
    boot_rev = {rule: np.empty(n_boot, dtype=float) for rule in all_rules}

    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        idx = rng.integers(0, n_customers, size=n_customers)
        r_b = rec_arr[idx]
        f_b = freq_arr[idx]
        m_b = mon_arr[idx]
        rep_b = rep_arr[idx]
        rev_b = rev_arr[idx]
        rank_b = base_order_full[idx]
        total_rev_b = float(rev_b.sum())

        # top_monetary
        top_chosen = np.argsort(rank_b, kind="stable")[:n_select]
        boot_rep["top_monetary"][b] = float(rep_b[top_chosen].mean())
        boot_rev["top_monetary"][b] = float(rev_b[top_chosen].sum()) / total_rev_b if total_rev_b > 0 else np.nan

        # rfm_score
        sample_rfm_df = pd.DataFrame({"Recency": r_b, "Frequency": f_b, "Monetary": m_b})
        rep_rfm, rev_rfm = _select_rfm_score_fast(sample_rfm_df, rank_b, rep_b, rev_b, n_select)
        boot_rep["rfm_score"][b] = rep_rfm
        boot_rev["rfm_score"][b] = rev_rfm

        # 4 clustering models
        for model_name in MODEL_NAMES:
            lbl_b = label_cols[model_name][idx]
            noise_b = noise_cols[model_name][idx]
            rep_m, rev_m = _select_by_cluster_priority_fast(
                lbl_b, noise_b, m_b, f_b, r_b, rank_b, rep_b, rev_b, n_select
            )
            boot_rep[model_name][b] = rep_m
            boot_rev[model_name][b] = rev_m

        # dbscan_vip_aware (past quantile inside bootstrap resample)
        q90_b = float(np.quantile(m_b, 0.90))
        vip_lbl_b = np.where((label_cols["dbscan"][idx] == "-1") & (m_b >= q90_b) & (f_b >= 5), "VIP_NOISE", label_cols["dbscan"][idx])
        vip_noise_b = vip_lbl_b == "-1"
        rep_v, rev_v = _select_by_cluster_priority_fast(
            vip_lbl_b, vip_noise_b, m_b, f_b, r_b, rank_b, rep_b, rev_b, n_select
        )
        boot_rep["dbscan_vip_aware"][b] = rep_v
        boot_rev["dbscan_vip_aware"][b] = rev_v

    summary_rows = []
    for rule in all_rules:
        pt_rep, pt_rev = point_estimates[rule]
        summary_rows.append({
            "phase": phase,
            "rule": rule,
            "repurchase_rate": round(pt_rep, 6),
            "repurchase_ci_low": round(float(np.percentile(boot_rep[rule], 2.5)), 6),
            "repurchase_ci_high": round(float(np.percentile(boot_rep[rule], 97.5)), 6),
            "revenue_share": round(pt_rev, 6),
            "revenue_ci_low": round(float(np.percentile(boot_rev[rule], 2.5)), 6),
            "revenue_ci_high": round(float(np.percentile(boot_rev[rule], 97.5)), 6),
        })

    diff_rows = []
    for model_rule in EVALUATED_POLICIES:
        for baseline_rule in BASELINES:
            d_rep = (boot_rep[model_rule] - boot_rep[baseline_rule]) * 100.0
            d_rev = (boot_rev[model_rule] - boot_rev[baseline_rule]) * 100.0
            pt_d_rep = (point_estimates[model_rule][0] - point_estimates[baseline_rule][0]) * 100.0
            pt_d_rev = (point_estimates[model_rule][1] - point_estimates[baseline_rule][1]) * 100.0
            rep_lo, rep_hi = np.percentile(d_rep, [2.5, 97.5])
            rev_lo, rev_hi = np.percentile(d_rev, [2.5, 97.5])
            p_rep = 2.0 * min(float(np.mean(d_rep <= 0)), float(np.mean(d_rep >= 0)))
            p_rev = 2.0 * min(float(np.mean(d_rev <= 0)), float(np.mean(d_rev >= 0)))
            diff_rows.append({
                "phase": phase,
                "model": model_rule,
                "baseline": baseline_rule,
                "n_boot": n_boot,
                "model_repurchase_pct": round(point_estimates[model_rule][0] * 100.0, 2),
                "baseline_repurchase_pct": round(point_estimates[baseline_rule][0] * 100.0, 2),
                "diff_repurchase_pp": round(pt_d_rep, 2),
                "repurchase_ci95_low_pp": round(float(rep_lo), 2),
                "repurchase_ci95_high_pp": round(float(rep_hi), 2),
                "repurchase_p_value": round(min(1.0, p_rep), 4),
                "repurchase_sig_95": bool((rep_lo > 0) or (rep_hi < 0)),
                "model_revenue_pct": round(point_estimates[model_rule][1] * 100.0, 2),
                "baseline_revenue_pct": round(point_estimates[baseline_rule][1] * 100.0, 2),
                "diff_revenue_pp": round(pt_d_rev, 2),
                "revenue_ci95_low_pp": round(float(rev_lo), 2),
                "revenue_ci95_high_pp": round(float(rev_hi), 2),
                "revenue_p_value": round(min(1.0, p_rev), 4),
                "revenue_sig_95": bool((rev_lo > 0) or (rev_hi < 0)),
            })
    return pd.DataFrame(summary_rows), pd.DataFrame(diff_rows)


def _fit_all_four_models(X: np.ndarray) -> dict[str, np.ndarray]:
    """Fit all 4 models with their Development-locked hyperparameters."""
    km = KMeans(n_clusters=4, init="k-means++", n_init=20, max_iter=300, random_state=42, algorithm="lloyd")
    ag = AgglomerativeClustering(n_clusters=4, linkage="ward", metric="euclidean")
    db = DBSCAN(eps=0.45, min_samples=8, metric="euclidean")
    gm = GaussianMixture(n_components=4, covariance_type="full", n_init=10, reg_covar=1e-6, max_iter=300, random_state=42)
    return {
        "kmeans": km.fit_predict(X),
        "agglomerative": ag.fit_predict(X),
        "dbscan": db.fit_predict(X),
        "gmm": gm.fit_predict(X),
    }


def _recompute_snapshot_rfm(
    tx: pd.DataFrame,
    spec: SnapshotSpec,
    mode: str,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, int, float]:
    """Build past-only RFM, scaled X, and future outcomes under cleaning/scaling perturbations."""
    snapshot = pd.Timestamp(spec.date)
    flags = [
        "is_exact_duplicate",
        "missing_customer_id",
        "is_cancellation",
        "nonpositive_quantity",
        "nonpositive_unit_price",
        "is_non_merchandise",
        "invalid_or_future_date",
    ]
    if mode in ("baseline", "robust_scaler"):
        active_mask = tx["included_in_rfm"].to_numpy(dtype=bool)
    elif mode == "keep_exact_duplicates":
        active_mask = ~tx[[f for f in flags if f != "is_exact_duplicate"]].any(axis=1).to_numpy(dtype=bool)
    elif mode == "keep_non_merchandise_codes":
        active_mask = ~tx[[f for f in flags if f != "is_non_merchandise"]].any(axis=1).to_numpy(dtype=bool)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    tx_mod = tx.copy()
    tx_mod["included_in_rfm"] = active_mask
    eligible = tx_mod.loc[tx_mod["included_in_rfm"]]
    obs = eligible.loc[eligible["InvoiceDate"].lt(snapshot)]
    fut = eligible.loc[eligible["InvoiceDate"].ge(snapshot) & eligible["InvoiceDate"].lt(spec.end)]

    rfm = build_rfm(obs, spec.date)
    logged = np.log1p(rfm[RFM_COLUMNS].to_numpy(dtype=float))
    scaler = RobustScaler() if mode == "robust_scaler" else StandardScaler()
    X = scaler.fit_transform(logged)

    fut_agg = fut.groupby("CustomerID", sort=True).agg(
        future_invoices=("InvoiceNo", "nunique"),
        future_revenue=("Amount", "sum"),
    )
    outcomes = pd.DataFrame({"CustomerID": rfm["CustomerID"]}).join(fut_agg, on="CustomerID")
    outcomes["future_invoices"] = outcomes["future_invoices"].fillna(0).astype(int)
    outcomes["future_revenue"] = outcomes["future_revenue"].fillna(0.0).round(2)
    outcomes["repurchased_in_90d"] = outcomes["future_invoices"].gt(0).astype(int)

    return rfm, X, outcomes, int(len(obs)), round(float(obs["Amount"].sum()), 2)


def run_sensitivity_and_agreement(
    data_dir: Path,
    outputs_dir: Path,
    phase: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute ARI sensitivity across scaler/cleaning variants and pairwise cross-model ARI."""
    tx = read_audited_transactions(data_dir / "transactions_clean.csv")
    spec = next(s for s in SNAPSHOTS if s.name == phase)

    rfm_base, features_base, outcomes_base = load_phase(data_dir, phase)
    base_labels: dict[str, np.ndarray] = {}
    for model_name in MODEL_NAMES:
        pred = pd.read_csv(outputs_dir / phase / f"{model_name}.csv", dtype={"CustomerID": "string", "cluster": "string"})
        merged = rfm_base[["CustomerID"]].merge(pred, on="CustomerID", validate="one_to_one")
        base_labels[model_name] = merged["cluster"].astype(int).to_numpy()

    # Cross-model ARI matrix on canonical outputs
    cross_rows = []
    for m1 in MODEL_NAMES:
        row = {"phase": phase, "model": m1}
        for m2 in MODEL_NAMES:
            row[m2] = round(float(adjusted_rand_score(base_labels[m1], base_labels[m2])), 4)
        cross_rows.append(row)
    cross_df = pd.DataFrame(cross_rows)

    base_obs = tx.loc[tx["included_in_rfm"] & tx["InvoiceDate"].lt(pd.Timestamp(spec.date))]
    base_obs_rows = int(len(base_obs))
    base_obs_amount = float(base_obs["Amount"].sum())

    # Base Top-15% revenue share per model
    base_rev_share = {}
    for model_name in MODEL_NAMES:
        lbl_df = pd.DataFrame({"CustomerID": rfm_base["CustomerID"], "cluster": base_labels[model_name].astype(str)})
        base_rev_share[model_name] = evaluate_cluster_priority(rfm_base, outcomes_base, lbl_df, model_name)["future_revenue_share"]

    sens_rows = []
    for scenario in ["robust_scaler", "keep_exact_duplicates", "keep_non_merchandise_codes"]:
        rfm_s, X_s, out_s, obs_rows_s, obs_amt_s = _recompute_snapshot_rfm(tx, spec, scenario)
        fitted_s = _fit_all_four_models(X_s)

        base_idx_df = pd.DataFrame({"CustomerID": rfm_base["CustomerID"], "idx_base": np.arange(len(rfm_base))})
        scen_idx_df = pd.DataFrame({"CustomerID": rfm_s["CustomerID"], "idx_scen": np.arange(len(rfm_s))})
        common = base_idx_df.merge(scen_idx_df, on="CustomerID", how="inner")
        ib = common["idx_base"].to_numpy()
        isc = common["idx_scen"].to_numpy()

        for model_name in MODEL_NAMES:
            y_b = base_labels[model_name][ib]
            y_s = fitted_s[model_name][isc]
            ari = float(adjusted_rand_score(y_b, y_s))
            nmi = float(normalized_mutual_info_score(y_b, y_s))

            ari_non_noise = np.nan
            if model_name == "dbscan":
                valid = (y_b != -1) & (y_s != -1)
                if valid.sum() > 1:
                    ari_non_noise = float(adjusted_rand_score(y_b[valid], y_s[valid]))

            lbl_df_s = pd.DataFrame({"CustomerID": rfm_s["CustomerID"], "cluster": fitted_s[model_name].astype(str)})
            rev_s = evaluate_cluster_priority(rfm_s, out_s, lbl_df_s, model_name)["future_revenue_share"]

            sens_rows.append({
                "phase": phase,
                "scenario": scenario,
                "model": model_name,
                "baseline_customers": int(len(rfm_base)),
                "scenario_customers": int(len(rfm_s)),
                "common_customers": int(len(common)),
                "extra_observation_rows": int(obs_rows_s - base_obs_rows),
                "extra_observation_amount_gbp": round(obs_amt_s - base_obs_amount, 2),
                "ari_vs_baseline": round(ari, 4),
                "ari_assigned_only": round(float(ari_non_noise), 4) if np.isfinite(ari_non_noise) else np.nan,
                "nmi_vs_baseline": round(nmi, 4),
                "baseline_clusters": int(len(set(base_labels[model_name]) - {-1})),
                "scenario_clusters": int(len(set(fitted_s[model_name]) - {-1})),
                "baseline_noise_pct": round(float(np.mean(base_labels[model_name] == -1) * 100.0), 2),
                "scenario_noise_pct": round(float(np.mean(fitted_s[model_name] == -1) * 100.0), 2),
                "baseline_top15_rev_pct": round(base_rev_share[model_name] * 100.0, 2),
                "scenario_top15_rev_pct": round(rev_s * 100.0, 2),
                "diff_top15_rev_pp": round((rev_s - base_rev_share[model_name]) * 100.0, 2),
            })

    return pd.DataFrame(sens_rows), cross_df


def _plot_bootstrap_and_sensitivity(
    final_diff_df: pd.DataFrame,
    final_sens_df: pd.DataFrame,
    figures_dir: Path,
) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel 1 & 2: Bootstrap 95% CI differences vs top_monetary & rfm_score on Final
    for ax, base_rule, title in [
        (axes[0], "top_monetary", "Chênh lệch Tỷ trọng DT 90 ngày (vs Top Monetary)"),
        (axes[1], "rfm_score", "Chênh lệch Tỷ trọng DT 90 ngày (vs RFM Score)"),
    ]:
        sub = final_diff_df.loc[final_diff_df["baseline"] == base_rule].copy()
        y_pos = np.arange(len(sub))
        x = sub["diff_revenue_pp"].to_numpy()
        err_low = x - sub["revenue_ci95_low_pp"].to_numpy()
        err_high = sub["revenue_ci95_high_pp"].to_numpy() - x
        colors = ["#16a34a" if sig and val > 0 else ("#dc2626" if sig and val < 0 else "#64748b")
                  for sig, val in zip(sub["revenue_sig_95"], x)]
        ax.errorbar(x, y_pos, xerr=[err_low, err_high], fmt="o", color="#0f172a", ecolor="#475569", elinewidth=2, capsize=4)
        ax.scatter(x, y_pos, color=colors, s=70, zorder=4)
        ax.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.2)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["model"])
        ax.invert_yaxis()
        ax.set_xlabel("Chênh lệch (điểm phần trăm, Final 95% Bootstrap CI)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)

    # Panel 3: ARI Sensitivity on Final
    piv = final_sens_df.pivot(index="model", columns="scenario", values="ari_vs_baseline")
    piv = piv.reindex(MODEL_NAMES)[["robust_scaler", "keep_exact_duplicates", "keep_non_merchandise_codes"]]
    piv.columns = ["RobustScaler", "Giữ dòng trùng", "Giữ mã phí"]
    piv.plot(kind="bar", ax=axes[2], color=["#2563eb", "#14b8a6", "#f59e0b"], edgecolor="#1e293b", width=0.72)
    axes[2].set_ylim(0, 1.12)
    axes[2].axhline(0.80, color="#dc2626", linestyle=":", linewidth=1.1, label="Ngưỡng ổn định 0.80")
    axes[2].set_title("Độ nhạy ARI theo Scaler & Quy tắc làm sạch (Final)", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Adjusted Rand Index (so với Baseline)")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=15)
    axes[2].legend(fontsize=8, loc="lower right")
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Kiểm định độ tin cậy Bootstrap (1.000 lần) và Phân tích độ nhạy tiền xử lý (ARI)", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_path = figures_dir / "bootstrap_ci_and_sensitivity.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_cleaned")
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "models" / "outputs")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports" / "temporal")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "reports" / "figures")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    final_diff = pd.DataFrame()
    final_sens = pd.DataFrame()

    for phase in ("development", "final"):
        out_dir = args.report_dir / phase
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_df, diff_df = run_bootstrap_ci(
            args.data_dir, args.outputs_dir, phase, n_boot=args.n_boot, seed=args.seed
        )
        summary_df.to_csv(out_dir / "bootstrap_rule_summary.csv", index=False)
        diff_df.to_csv(out_dir / "bootstrap_ci_comparison.csv", index=False)

        sens_df, cross_df = run_sensitivity_and_agreement(args.data_dir, args.outputs_dir, phase)
        sens_df.to_csv(out_dir / "sensitivity_ari.csv", index=False)
        cross_df.to_csv(out_dir / "cross_model_ari.csv", index=False)

        if phase == "final":
            final_diff = diff_df
            final_sens = sens_df

        print(f"\n=== [{phase.upper()}] Bootstrap 95% CI ({args.n_boot} iterations) ===")
        print(diff_df[[
            "model", "baseline", "diff_repurchase_pp", "repurchase_ci95_low_pp", "repurchase_ci95_high_pp",
            "diff_revenue_pp", "revenue_ci95_low_pp", "revenue_ci95_high_pp", "revenue_sig_95"
        ]].to_string(index=False))

        print(f"\n=== [{phase.upper()}] Sensitivity Analysis (ARI vs Baseline) ===")
        print(sens_df[[
            "scenario", "model", "common_customers", "extra_observation_rows",
            "ari_vs_baseline", "nmi_vs_baseline", "diff_top15_rev_pp"
        ]].to_string(index=False))

        print(f"\n=== [{phase.upper()}] Pairwise Cross-Model ARI ===")
        print(cross_df.to_string(index=False))

    fig_path = _plot_bootstrap_and_sensitivity(final_diff, final_sens, args.figures_dir)
    print(f"\nSaved figure: {fig_path}")
    print(f"Completed statistical & sensitivity analysis in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
