"""
Xây dựng và đánh giá mô hình phân cụm Gaussian Mixture Model (GMM) cho bài toán
Phân khúc Khách hàng Online Retail theo hợp đồng dữ liệu temporal.

Nhiệm vụ:
1. Huấn luyện trên ba đặc trưng chuẩn hóa chung (`Recency_scaled`, `Frequency_scaled`, `Monetary_scaled`)
   tại snapshot Development (trước 2011-06-01, N=2.716) — không dùng snapshot full-year hay outcome tương lai.
2. Quét số thành phần k=2..10 kết hợp kiểm tra ổn định `n_init=10` và nhạy cảm `reg_covar` / `covariance_type`
   để phát hiện hiện tượng sụp đổ phương sai trên trục `Frequency_scaled` rời rạc khi k >= 5.
3. Chọn cấu hình tối ưu trên Development (k=4, covariance_type='full', n_init=10, reg_covar=1e-6),
   đánh số cụm xác định theo giá trị RFM và xuất cả nhãn cứng (`CustomerID,cluster`) lẫn xác suất mềm (`Prob_Cluster_*`).
4. Áp dụng nguyên cấu hình đã chốt lên Final (trước 2011-09-01, N=3.314) phục vụ kiểm định 90 ngày.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from retail_segmentation.evaluation import evaluate_labels  # noqa: E402
from retail_segmentation.pipeline import FEATURE_COLUMNS, RFM_COLUMNS  # noqa: E402
from retail_segmentation.temporal_evaluation import load_phase  # noqa: E402

DATA_DIR = ROOT / "data_cleaned"
FIGURES_DIR = ROOT / "reports" / "figures"
TABLES_DIR = ROOT / "reports" / "tables"
OUTPUTS_ROOT = ROOT / "models" / "outputs"

K_VALUES = tuple(range(2, 11))
RANDOM_STATE = 42
N_INIT = 10
REG_COVAR = 1e-6
MAX_ITER = 300
COVARIANCE_TYPE = "full"
MIN_CLUSTER_SHARE = 0.10
CHOICE_RANGE = (3, 6)
STABILITY_SEEDS = tuple(range(10))
STABILITY_SAMPLE_FRACTION = 0.8

PALETTE = ["#2563eb", "#14b8a6", "#f59e0b", "#8b5cf6", "#ec4899", "#06b6d4", "#84cc16", "#f97316"]


def load_model_inputs(data_dir: Path, phase: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc RFM gốc và feature của một phase mà KHÔNG đọc outcome (dùng cho Final)."""
    phase_dir = data_dir / "temporal" / phase
    rfm = pd.read_csv(phase_dir / "rfm_customers.csv", dtype={"CustomerID": "string"})
    feat = pd.read_csv(phase_dir / "rfm_model_features.csv", dtype={"CustomerID": "string"})
    for name, table in (("rfm", rfm), ("features", feat)):
        if table["CustomerID"].isna().any() or table["CustomerID"].duplicated().any():
            raise ValueError(f"{phase} {name} has missing or duplicate CustomerID")
    if set(rfm["CustomerID"]) != set(feat["CustomerID"]):
        raise ValueError(f"{phase}: RFM and feature customer sets differ")
    if not set(FEATURE_COLUMNS) <= set(feat.columns):
        raise ValueError(f"{phase}: shared features are incomplete")
    if {"repurchased_in_90d", "future_revenue", "future_invoices"} & set(feat.columns):
        raise ValueError(f"{phase}: future outcomes leaked into model features")
    return rfm, feat


def feature_matrix(feat: pd.DataFrame) -> np.ndarray:
    """Ma trận X đúng ba cột `_scaled` theo thứ tự hợp đồng; không chuẩn hóa lại."""
    X = feat[FEATURE_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains missing or non-finite values")
    return X


def gmm_parameters(
    k: int,
    *,
    covariance_type: str = COVARIANCE_TYPE,
    n_init: int = N_INIT,
    reg_covar: float = REG_COVAR,
    random_state: int = RANDOM_STATE,
) -> dict:
    return {
        "n_components": int(k),
        "covariance_type": covariance_type,
        "n_init": int(n_init),
        "reg_covar": float(reg_covar),
        "max_iter": MAX_ITER,
        "init_params": "kmeans",
        "random_state": int(random_state),
    }


def fit_gmm(
    X: np.ndarray,
    k: int,
    *,
    covariance_type: str = COVARIANCE_TYPE,
    n_init: int = N_INIT,
    reg_covar: float = REG_COVAR,
    random_state: int = RANDOM_STATE,
) -> tuple[GaussianMixture, np.ndarray, np.ndarray, float]:
    """Fit GMM với tham số chuẩn và đo thời gian chạy (giây)."""
    params = gmm_parameters(
        k,
        covariance_type=covariance_type,
        n_init=n_init,
        reg_covar=reg_covar,
        random_state=random_state,
    )
    model = GaussianMixture(**params)
    t0 = time.perf_counter()
    labels = model.fit_predict(X)
    probs = model.predict_proba(X)
    runtime = time.perf_counter() - t0
    return model, labels, probs, runtime


def relabel_gmm_by_value(
    means: np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Đánh số lại cụm GMM theo điểm giá trị tâm (-R + F + M, thang scaled); đồng bộ cả cột xác suất mềm."""
    means = np.asarray(means, dtype=float)
    score = -means[:, 0] + means[:, 1] + means[:, 2]
    order = np.argsort(-score, kind="stable")
    mapping = np.empty_like(order)
    mapping[order] = np.arange(len(order))
    relabeled = mapping[np.asarray(labels, dtype=int)]
    reordered_probs = np.asarray(probs, dtype=float)[:, order]
    return relabeled, reordered_probs, means[order]


def stability_ari_gmm(
    X: np.ndarray,
    k: int,
    reference_labels: np.ndarray,
    *,
    covariance_type: str = COVARIANCE_TYPE,
    n_init: int = N_INIT,
    reg_covar: float = REG_COVAR,
    seeds: tuple[int, ...] = STABILITY_SEEDS,
    sample_fraction: float = STABILITY_SAMPLE_FRACTION,
) -> tuple[float, float]:
    """Đo độ ổn định phân cụm GMM trên các tập con 80% dữ liệu (ARI)."""
    scores = []
    n_sample = max(k + 2, int(round(len(X) * sample_fraction)))
    for seed in seeds:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), size=n_sample, replace=False)
        model = GaussianMixture(
            **gmm_parameters(
                k,
                covariance_type=covariance_type,
                n_init=n_init,
                reg_covar=reg_covar,
                random_state=seed,
            )
        ).fit(X[idx])
        scores.append(adjusted_rand_score(reference_labels, model.predict(X)))
    return float(np.mean(scores)), float(np.min(scores))


def search_gmm_k(
    X: np.ndarray,
    k_values: tuple[int, ...] = K_VALUES,
    *,
    covariance_type: str = COVARIANCE_TYPE,
    n_init: int = N_INIT,
    reg_covar: float = REG_COVAR,
    with_stability: bool = True,
) -> pd.DataFrame:
    """Quét số cụm k từ 2..10 trên tập Development bằng BIC, AIC và các chỉ số hình học chung."""
    rows = []
    prev_bic: float | None = None
    for k in k_values:
        model, labels, probs, runtime = fit_gmm(
            X, k, covariance_type=covariance_type, n_init=n_init, reg_covar=reg_covar
        )
        labels, probs, _ = relabel_gmm_by_value(model.means_, labels, probs)
        ev = evaluate_labels(X, labels, model_name=f"gmm_k{k}", runtime_seconds=runtime)
        sizes = np.array(list(ev["cluster_sizes"].values()))
        bic = float(model.bic(X))
        aic = float(model.aic(X))
        bic_delta = (bic - prev_bic) if prev_bic is not None else np.nan
        prev_bic = bic
        min_eig = float(
            min(np.min(np.linalg.eigvalsh(cov)) for cov in model.covariances_)
        ) if covariance_type == "full" else float(np.min(model.covariances_))
        ari_mean, ari_min = (
            stability_ari_gmm(
                X,
                k,
                labels,
                covariance_type=covariance_type,
                n_init=n_init,
                reg_covar=reg_covar,
            )
            if with_stability
            else (np.nan, np.nan)
        )
        max_probs = probs.max(axis=1)
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
        rows.append(
            {
                "k": int(k),
                "bic": round(bic, 2),
                "bic_delta": round(float(bic_delta), 2) if np.isfinite(bic_delta) else np.nan,
                "aic": round(aic, 2),
                "log_likelihood_per_sample": round(float(model.score(X)), 4),
                "silhouette": round(float(ev["silhouette"]), 4) if np.isfinite(ev["silhouette"]) else np.nan,
                "davies_bouldin": round(float(ev["davies_bouldin"]), 4) if np.isfinite(ev["davies_bouldin"]) else np.nan,
                "calinski_harabasz": round(float(ev["calinski_harabasz"]), 2)
                if np.isfinite(ev["calinski_harabasz"])
                else np.nan,
                "min_cluster_size": int(sizes.min()),
                "min_cluster_share": round(float(sizes.min() / len(X)), 4),
                "largest_cluster_share": round(float(sizes.max() / len(X)), 4),
                "mean_max_prob": round(float(max_probs.mean()), 4),
                "mean_entropy": round(float(entropy.mean()), 4),
                "min_cov_eigenvalue": float(f"{min_eig:.3e}"),
                "converged": bool(model.converged_),
                "n_iter": int(model.n_iter_),
                "ari_mean": round(ari_mean, 4) if np.isfinite(ari_mean) else np.nan,
                "ari_min": round(ari_min, 4) if np.isfinite(ari_min) else np.nan,
                "runtime_seconds": round(float(runtime), 4),
                "cluster_sizes": json.dumps(ev["cluster_sizes"]),
            }
        )
    return pd.DataFrame(rows)


def sensitivity_reg_covar_and_cov_type(X: np.ndarray) -> pd.DataFrame:
    """Kiểm tra độ nhạy của n_init, reg_covar và covariance_type đối với sụp đổ phương sai trên Development."""
    rows = []
    configs = [
        (k, cov_type, n_init, reg)
        for cov_type in ("full", "tied", "diag", "spherical")
        for k in (4, 5, 6, 7)
        for n_init, reg in ([(1, 1e-6), (10, 1e-6), (10, 1e-4), (10, 1e-3)] if cov_type == "full" else [(10, 1e-6)])
    ]
    for k, cov_type, n_init, reg in configs:
        model, labels, probs, runtime = fit_gmm(
            X, k, covariance_type=cov_type, n_init=n_init, reg_covar=reg, random_state=RANDOM_STATE
        )
        ev = evaluate_labels(X, labels, model_name=f"gmm_{cov_type}_k{k}", runtime_seconds=runtime)
        sizes = np.array(list(ev["cluster_sizes"].values()))
        rows.append(
            {
                "k": int(k),
                "covariance_type": cov_type,
                "n_init": int(n_init),
                "reg_covar": float(reg),
                "bic": round(float(model.bic(X)), 2),
                "aic": round(float(model.aic(X)), 2),
                "silhouette": round(float(ev["silhouette"]), 4) if np.isfinite(ev["silhouette"]) else np.nan,
                "davies_bouldin": round(float(ev["davies_bouldin"]), 4) if np.isfinite(ev["davies_bouldin"]) else np.nan,
                "min_cluster_size": int(sizes.min()),
                "min_cluster_share": round(float(sizes.min() / len(X)), 4),
                "converged": bool(model.converged_),
                "n_iter": int(model.n_iter_),
                "mean_max_prob": round(float(probs.max(axis=1).mean()), 4),
                "runtime_seconds": round(float(runtime), 4),
            }
        )
    return pd.DataFrame(rows)


def choose_gmm_k(search_df: pd.DataFrame) -> tuple[int, str]:
    """Chọn số cụm k tối ưu theo điểm khuỷu BIC (Kneedle) mà không tách dải vi mô (<10%)."""
    lo, hi = CHOICE_RANGE
    in_range = search_df.loc[search_df["k"].between(lo, hi) & search_df["converged"]]
    valid = in_range.loc[in_range["min_cluster_share"].ge(MIN_CLUSTER_SHARE)]
    if valid.empty:
        valid = in_range if not in_range.empty else search_df
    # Chọn k có bước nhảy giảm BIC (|bic_delta|) mạnh nhất / điểm khuỷu đầu tiên trước khi tách dải rời rạc F=3
    if "bic_delta" in valid.columns and valid["bic_delta"].notna().any():
        best = valid.loc[valid["bic_delta"].idxmin()]
    else:
        best = valid.loc[valid["bic"].idxmin()]
    chosen = int(best["k"])
    reason = (
        f"Trong k∈[{lo},{hi}] hội tụ và giữ quy mô cụm nhỏ nhất ≥ {MIN_CLUSTER_SHARE:.0%} "
        f"(tránh tách dải rời rạc Frequency=3 khi k≥5), k={chosen} là điểm khuỷu BIC lớn nhất "
        f"(BIC={best['bic']:,.2f}, ΔBIC={best.get('bic_delta', float('nan')):,.2f}), "
        f"Silhouette={best['silhouette']:.4f}, cụm nhỏ nhất={best['min_cluster_share']:.2%}."
    )
    return chosen, reason


def profile_clusters(
    customer_ids: pd.Series,
    labels: np.ndarray,
    probs: np.ndarray,
    rfm: pd.DataFrame,
    outcomes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Tạo hồ sơ từng cụm GMM từ RFM gốc và xác suất hậu nghiệm."""
    df = pd.DataFrame(
        {
            "CustomerID": customer_ids.astype("string").to_numpy(),
            "cluster": np.asarray(labels, dtype=int),
            "max_prob": probs.max(axis=1),
            "entropy": -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1),
        }
    ).merge(rfm, on="CustomerID", validate="one_to_one")
    if outcomes is not None:
        df = df.merge(
            outcomes[["CustomerID", "repurchased_in_90d", "future_revenue"]],
            on="CustomerID",
            validate="one_to_one",
        )
    total_m = float(df["Monetary"].sum())
    rows = []
    for cid, grp in df.groupby("cluster", sort=True):
        row = {
            "cluster": int(cid),
            "customers": int(len(grp)),
            "customer_share": round(len(grp) / len(df), 4),
            "recency_median": float(grp["Recency"].median()),
            "frequency_median": float(grp["Frequency"].median()),
            "frequency_mean": round(float(grp["Frequency"].mean()), 2),
            "monetary_median": round(float(grp["Monetary"].median()), 2),
            "monetary_mean": round(float(grp["Monetary"].mean()), 2),
            "monetary_share": round(float(grp["Monetary"].sum()) / total_m, 4),
            "mean_posterior_prob": round(float(grp["max_prob"].mean()), 4),
            "mean_entropy": round(float(grp["entropy"].mean()), 4),
            "boundary_customers_lt70": int((grp["max_prob"] < 0.7).sum()),
        }
        if outcomes is not None:
            total_future = float(df["future_revenue"].sum())
            row.update(
                {
                    "repurchase_rate_90d": round(float(grp["repurchased_in_90d"].mean()), 4),
                    "future_revenue_mean": round(float(grp["future_revenue"].mean()), 2),
                    "future_revenue_share": round(float(grp["future_revenue"].sum()) / total_future, 4)
                    if total_future > 0
                    else np.nan,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def export_gmm_outputs(
    outputs_root: Path,
    tables_dir: Path,
    phase: str,
    customer_ids: pd.Series,
    labels: np.ndarray,
    probs: np.ndarray,
    runtime: float,
    params: dict,
    metrics: dict,
    selection: dict,
) -> tuple[Path, Path, Path]:
    """Xuất `<phase>/gmm.csv` (2 cột chuẩn), `<phase>/gmm.json` và bảng xác suất mềm tại `reports/tables/`."""
    phase_dir = outputs_root / phase
    phase_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    csv_path = phase_dir / "gmm.csv"
    pd.DataFrame(
        {
            "CustomerID": customer_ids.astype("string").to_numpy(),
            "cluster": np.asarray(labels, dtype=int).astype(str),
        }
    ).to_csv(csv_path, index=False)

    json_path = phase_dir / "gmm.json"
    metadata = {
        "model": "gmm",
        "phase": phase,
        "customers": int(len(labels)),
        "runtime_seconds": round(float(runtime), 6),
        "parameters": params,
        "metrics": metrics,
        "selection": selection,
    }
    json_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    prob_df = pd.DataFrame(
        {
            "CustomerID": customer_ids.astype("string").to_numpy(),
            "cluster": np.asarray(labels, dtype=int),
        }
    )
    for i in range(probs.shape[1]):
        prob_df[f"Prob_Cluster_{i}"] = np.round(probs[:, i], 6)
    prob_df["max_prob"] = np.round(probs.max(axis=1), 6)
    prob_df["entropy"] = np.round(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1), 6)
    prob_path = tables_dir / f"gmm_probabilities_{phase}.csv"
    prob_df.to_csv(prob_path, index=False)

    return csv_path, json_path, prob_path


def _plot_bic_aic(search_df: pd.DataFrame, chosen_k: int, figures_dir: Path) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    k = search_df["k"]
    axes[0].plot(k, search_df["bic"], marker="o", label="BIC", color=PALETTE[0])
    axes[0].plot(k, search_df["aic"], marker="s", label="AIC", color=PALETTE[2])
    axes[0].axvline(chosen_k, color="#dc2626", linestyle="--", label=f"k chọn = {chosen_k}")
    axes[0].set(xlabel="Số cụm (k)", ylabel="Score (thấp hơn tốt hơn)", title="BIC & AIC trên Development", xticks=list(k))
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(k, search_df["silhouette"], marker="o", color=PALETTE[1])
    axes[1].axvline(chosen_k, color="#dc2626", linestyle="--", label=f"k chọn = {chosen_k}")
    axes[1].set(xlabel="Số cụm (k)", ylabel="Silhouette Score", title="Silhouette theo k", xticks=list(k))
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(k, search_df["min_cluster_share"] * 100, marker="^", color=PALETTE[3], label="Tỷ trọng cụm nhỏ nhất (%)")
    axes[2].axhline(MIN_CLUSTER_SHARE * 100, color="#dc2626", linestyle=":", label=f"Ngưỡng {MIN_CLUSTER_SHARE:.0%}")
    axes[2].axvline(chosen_k, color="#dc2626", linestyle="--", alpha=0.6)
    axes[2].set(xlabel="Số cụm (k)", ylabel="% khách hàng", title="Kiểm tra sụp đổ cụm nhỏ (k >= 5)", xticks=list(k))
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Lựa chọn số cụm GMM (n_init=10, reg_covar=1e-6) trên Development", y=1.02)
    fig.tight_layout()
    path = figures_dir / "gmm_bic_aic.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_clusters_pca(
    X: np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
    chosen_k: int,
    figures_dir: Path,
) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    max_probs = probs.max(axis=1)
    ev = pca.explained_variance_ratio_

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for cid in range(chosen_k):
        mask = labels == cid
        axes[0].scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=14,
            alpha=0.65,
            color=PALETTE[cid % len(PALETTE)],
            label=f"Cụm {cid} (n={mask.sum():,})",
        )
    axes[0].set(
        xlabel=f"PC1 ({ev[0]:.1%} phương sai)",
        ylabel=f"PC2 ({ev[1]:.1%} phương sai)",
        title=f"Phân cụm cứng GMM (k={chosen_k}) qua PCA 2D",
    )
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    sc = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=max_probs, cmap="viridis", s=14, alpha=0.75, vmin=0.4, vmax=1.0)
    cbar = plt.colorbar(sc, ax=axes[1])
    cbar.set_label("Xác suất hậu nghiệm lớn nhất P(cluster | x)")
    axes[1].set(
        xlabel=f"PC1 ({ev[0]:.1%} phương sai)",
        ylabel=f"PC2 ({ev[1]:.1%} phương sai)",
        title="Độ chắc chắn phân bổ mềm (Soft Clustering)",
    )
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    path = figures_dir / "gmm_clusters_pca.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def run_gmm(
    *,
    k_override: int | None = None,
    skip_figures: bool = False,
    data_dir: Path = DATA_DIR,
    outputs_root: Path = OUTPUTS_ROOT,
    reports_dir: Path = ROOT / "reports",
) -> dict:
    """Chạy đầy đủ quy trình GMM trên Development và Final theo hợp đồng dữ liệu."""
    figures_dir = reports_dir / "figures"
    tables_dir = reports_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("      MÔ HÌNH GMM THEO HỢP ĐỒNG TEMPORAL (THÀNH VIÊN 4)")
    print("=" * 65)

    # 1. Đọc Development và quét k = 2..10 (chỉ trên X chuẩn hóa)
    dev_rfm, dev_feat, dev_outcomes = load_phase(data_dir, "development")
    X_dev = feature_matrix(dev_feat)

    search_df = search_gmm_k(X_dev, K_VALUES)
    search_df.to_csv(tables_dir / "gmm_k_search_development.csv", index=False)

    sens_df = sensitivity_reg_covar_and_cov_type(X_dev)
    sens_df.to_csv(tables_dir / "gmm_reg_covar_sensitivity_development.csv", index=False)

    if k_override is not None:
        chosen_k = int(k_override)
        reason = f"k={chosen_k} được chỉ định qua tham số --k."
    else:
        chosen_k, reason = choose_gmm_k(search_df)
    print(f"[1/4] Development (N={len(X_dev):,}): {reason}")

    # 2. Huấn luyện GMM tối ưu trên Development
    dev_model, dev_labels_raw, dev_probs_raw, dev_runtime = fit_gmm(X_dev, chosen_k)
    dev_labels, dev_probs, _ = relabel_gmm_by_value(dev_model.means_, dev_labels_raw, dev_probs_raw)
    dev_ev = evaluate_labels(X_dev, dev_labels, model_name="gmm", runtime_seconds=dev_runtime)
    dev_profile = profile_clusters(dev_feat["CustomerID"], dev_labels, dev_probs, dev_rfm, dev_outcomes)
    dev_profile.to_csv(tables_dir / "gmm_development_cluster_profiles.csv", index=False)

    params = gmm_parameters(chosen_k)
    selection = {
        "k_values": list(K_VALUES),
        "chosen_k": chosen_k,
        "rule": reason,
        "bic_development": round(float(dev_model.bic(X_dev)), 2),
        "aic_development": round(float(dev_model.aic(X_dev)), 2),
        "converged": bool(dev_model.converged_),
    }
    dev_metrics = {
        "customers": dev_ev["customers"],
        "n_clusters": dev_ev["n_clusters"],
        "cluster_sizes": dev_ev["cluster_sizes"],
        "silhouette": round(float(dev_ev["silhouette"]), 4),
        "davies_bouldin": round(float(dev_ev["davies_bouldin"]), 4),
        "calinski_harabasz": round(float(dev_ev["calinski_harabasz"]), 2),
        "bic": round(float(dev_model.bic(X_dev)), 2),
        "aic": round(float(dev_model.aic(X_dev)), 2),
    }

    dev_csv, dev_json, dev_prob_csv = export_gmm_outputs(
        outputs_root,
        tables_dir,
        "development",
        dev_feat["CustomerID"],
        dev_labels,
        dev_probs,
        dev_runtime,
        params,
        dev_metrics,
        selection,
    )
    joblib.dump(dev_model, tables_dir / "gmm_development_model.joblib")

    if not skip_figures:
        _plot_bic_aic(search_df, chosen_k, figures_dir)
        _plot_clusters_pca(X_dev, dev_labels, dev_probs, chosen_k, figures_dir)

    # 3. Áp dụng cấu hình đã chốt lên Final (không đọc outcome Final)
    fin_rfm, fin_feat = load_model_inputs(data_dir, "final")
    X_fin = feature_matrix(fin_feat)
    fin_model, fin_labels_raw, fin_probs_raw, fin_runtime = fit_gmm(X_fin, chosen_k)
    fin_labels, fin_probs, _ = relabel_gmm_by_value(fin_model.means_, fin_labels_raw, fin_probs_raw)
    fin_ev = evaluate_labels(X_fin, fin_labels, model_name="gmm", runtime_seconds=fin_runtime)
    fin_profile = profile_clusters(fin_feat["CustomerID"], fin_labels, fin_probs, fin_rfm, outcomes=None)
    fin_profile.to_csv(tables_dir / "gmm_final_cluster_profiles.csv", index=False)

    fin_metrics = {
        "customers": fin_ev["customers"],
        "n_clusters": fin_ev["n_clusters"],
        "cluster_sizes": fin_ev["cluster_sizes"],
        "silhouette": round(float(fin_ev["silhouette"]), 4),
        "davies_bouldin": round(float(fin_ev["davies_bouldin"]), 4),
        "calinski_harabasz": round(float(fin_ev["calinski_harabasz"]), 2),
        "bic": round(float(fin_model.bic(X_fin)), 2),
        "aic": round(float(fin_model.aic(X_fin)), 2),
    }
    fin_csv, fin_json, fin_prob_csv = export_gmm_outputs(
        outputs_root,
        tables_dir,
        "final",
        fin_feat["CustomerID"],
        fin_labels,
        fin_probs,
        fin_runtime,
        params,
        fin_metrics,
        {**selection, "converged_final": bool(fin_model.converged_)},
    )
    joblib.dump(fin_model, tables_dir / "gmm_final_model.joblib")

    print("\n--- Bảng quét k=2..10 trên Development ---")
    print(
        search_df[
            ["k", "bic", "bic_delta", "silhouette", "davies_bouldin", "min_cluster_size", "min_cluster_share", "ari_mean", "converged"]
        ].to_string(index=False)
    )
    print(f"\n[Development] Silhouette={dev_metrics['silhouette']:.4f} | DBI={dev_metrics['davies_bouldin']:.4f} | CHI={dev_metrics['calinski_harabasz']:.1f}")
    print(f"[Final]       Silhouette={fin_metrics['silhouette']:.4f} | DBI={fin_metrics['davies_bouldin']:.4f} | CHI={fin_metrics['calinski_harabasz']:.1f}")
    print(f"\nĐã xuất:\n - {dev_csv}\n - {fin_csv}\n - {dev_prob_csv}\n - {fin_prob_csv}")

    return {
        "chosen_k": chosen_k,
        "development": dev_metrics,
        "final": fin_metrics,
        "search_df": search_df,
        "sensitivity_df": sens_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy GMM theo hợp đồng temporal của nhóm 29")
    parser.add_argument("--k", type=int, help="Ghi đè số cụm k")
    parser.add_argument("--skip-figures", action="store_true", help="Bỏ qua xuất biểu đồ")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--outputs-root", type=Path, default=OUTPUTS_ROOT)
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    run_gmm(
        k_override=args.k,
        skip_figures=args.skip_figures,
        data_dir=args.data_dir,
        outputs_root=args.outputs_root,
        reports_dir=args.reports_dir,
    )


if __name__ == "__main__":
    main()
