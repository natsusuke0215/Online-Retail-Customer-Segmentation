"""Run Direction 1 analytics: RFM+ ablation, Dev->Final Sankey migration, and cluster market baskets."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from retail_segmentation.direction1 import (  # noqa: E402
    compute_cluster_migration,
    mine_cluster_market_baskets,
    run_rfm_plus_ablation,
)


def _plot_ablation(ablation_df: pd.DataFrame, figures_dir: Path) -> Path:
    fin = ablation_df.loc[ablation_df["phase"] == "final"].copy()
    models = ["kmeans", "agglomerative", "dbscan", "gmm"]
    piv_rev = fin.pivot(index="model", columns="feature_set", values="top15_revenue_share_pct").reindex(models)
    piv_rep = fin.pivot(index="model", columns="feature_set", values="top15_repurchase_pct").reindex(models)
    piv_sil = fin.pivot(index="model", columns="feature_set", values="silhouette").reindex(models)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for ax, piv, title, ylabel, ylim in [
        (axes[0], piv_sil, "Silhouette Score (RFM 3D vs RFM+ 10D)", "Silhouette Score", (0, 0.45)),
        (axes[1], piv_rep, "Top-15% Tỷ lệ mua lại 90d (%)", "Tỷ lệ mua lại (%)", (55, 100)),
        (axes[2], piv_rev, "Top-15% Tỷ trọng Doanh thu 90d (%)", "Tỷ trọng Doanh thu (%)", (20, 72)),
    ]:
        sub = piv[["rfm_3d", "rfm_plus_10d"]]
        sub.columns = ["RFM (3 đặc trưng)", "RFM+ (10 đặc trưng)"]
        sub.plot(kind="bar", ax=ax, color=["#2563eb", "#f59e0b"], edgecolor="#1e293b", width=0.68)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("")
        ax.set_ylim(*ylim)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Ablation Study (Final N=3.314): So sánh Không gian RFM 3D vs RFM+ 10D mở rộng", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_path = figures_dir / "direction1_ablation_rfm_plus.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_migration(migration_df: pd.DataFrame, figures_dir: Path) -> Path:
    sub = migration_df.loc[(migration_df["model"] == "kmeans") & (migration_df["is_returning_cohort"])].copy()
    piv = sub.pivot(index="dev_segment", columns="fin_segment", values="transition_share_from_source_pct").fillna(0.0).astype(float)
    piv_cnt = sub.pivot(index="dev_segment", columns="fin_segment", values="customers").fillna(0).astype(int)

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    vals = piv.to_numpy(dtype=float)
    im = ax.imshow(vals, cmap="Greys", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_xticklabels(piv.columns, rotation=18, ha="right", fontsize=8.8)
    ax.set_yticklabels(piv.index, fontsize=8.8)
    ax.set_xlabel("Phân khúc tại Final (< 2011-09-01)")
    ax.set_ylabel("Phân khúc tại Development (< 2011-06-01)")
    ax.set_title("Ma trận Dịch chuyển Phân khúc (K-Means, Cohort 2.716 khách chung)", fontsize=11, fontweight="bold")

    cnts = piv_cnt.to_numpy(dtype=int)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            text_color = "white" if vals[i, j] > 55 else "black"
            ax.text(j, i, f"{vals[i, j]:.1f}%\n({cnts[i, j]})", ha="center", va="center", color=text_color, fontsize=8.5, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Tỷ lệ chuyển dịch từ phân khúc nguồn (%)")
    fig.tight_layout()
    out_path = figures_dir / "direction1_cluster_migration.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_market_basket(gw_df: pd.DataFrame, rules_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    top_gw = gw_df.head(8).iloc[::-1]
    labels_gw = [f"{c}: {str(d)[:26]}" for c, d in zip(top_gw["StockCode"], top_gw["Description"])]
    axes[0].barh(labels_gw, top_gw["repurchase_rate_90d_pct"], color="#2563eb", edgecolor="#1e293b")
    base_pct = float(top_gw["baseline_f1_repurchase_pct"].iloc[0]) if len(top_gw) else 35.0
    axes[0].axvline(base_pct, color="#dc2626", linestyle="--", label=f"TB nhóm F=1 ({base_pct:.1f}%)")
    axes[0].set_title("Top Sản phẩm Gateway (Nhóm F=1 mua lần đầu dễ quay lại 90d)", fontsize=10.2, fontweight="bold")
    axes[0].set_xlabel("Tỷ lệ mua lại trong 90 ngày (%)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, axis="x", alpha=0.3)

    if not rules_df.empty:
        top_r = rules_df.sort_values(["lift", "confidence_pct"], ascending=[False, False]).head(8).iloc[::-1]
        r_labels = [f"[{s.split('.')[0]}] {a}->{b}" for s, a, b in zip(top_r["segment"], top_r["antecedent_code"], top_r["consequent_code"])]
        axes[1].barh(r_labels, top_r["lift"], color="#14b8a6", edgecolor="#1e293b")
        axes[1].set_title("Top Luật Kết hợp Sản phẩm theo Phân khúc (Lift)", fontsize=10.2, fontweight="bold")
        axes[1].set_xlabel("Lift (Độ nâng liên kết)")
        axes[1].grid(True, axis="x", alpha=0.3)

    fig.tight_layout()
    out_path = figures_dir / "direction1_market_basket.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_cleaned")
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "models" / "outputs")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports" / "temporal")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "reports" / "figures")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    ablation_df, plus_profiles_df, _ = run_rfm_plus_ablation(args.data_dir, args.outputs_dir)
    ablation_df.to_csv(args.report_dir / "direction1_rfm_plus_ablation.csv", index=False)
    plus_profiles_df.to_csv(args.report_dir / "direction1_rfm_plus_profiles_final.csv", index=False)

    migration_df, _ = compute_cluster_migration(args.data_dir, args.outputs_dir)
    migration_df.to_csv(args.report_dir / "direction1_cluster_migration.csv", index=False)

    top_prods_df, rules_df, gw_df = mine_cluster_market_baskets(args.data_dir, args.outputs_dir, phase="final")
    top_prods_df.to_csv(args.report_dir / "direction1_cluster_top_products.csv", index=False)
    rules_df.to_csv(args.report_dir / "direction1_cluster_association_rules.csv", index=False)
    gw_df.to_csv(args.report_dir / "direction1_gateway_products_f1.csv", index=False)

    _plot_ablation(ablation_df, args.figures_dir)
    _plot_migration(migration_df, args.figures_dir)
    _plot_market_basket(gw_df, rules_df, args.figures_dir)

    print("=== [DIRECTION 1] ABLATION RFM (3D) vs RFM+ (10D) ON FINAL ===")
    print(
        ablation_df.loc[ablation_df["phase"] == "final", [
            "model", "feature_set", "n_clusters", "noise_pct", "silhouette",
            "top15_repurchase_pct", "top15_revenue_share_pct", "ari_vs_rfm_3d"
        ]].to_string(index=False)
    )
    print("\n=== [DIRECTION 1] RFM+ K-MEANS PROFILES ON FINAL ===")
    print(plus_profiles_df.to_string(index=False))

    print("\n=== [DIRECTION 1] K-MEANS MIGRATION TRANSITIONS (RETURNING COHORT N=2,716) ===")
    km_mig = migration_df.loc[(migration_df["model"] == "kmeans") & (migration_df["is_returning_cohort"])]
    print(km_mig[["dev_segment", "fin_segment", "customers", "transition_share_from_source_pct", "final_repurchase_rate_pct"]].to_string(index=False))

    print("\n=== [DIRECTION 1] TOP ASSOCIATION RULES BY SEGMENT (FINAL) ===")
    if not rules_df.empty:
        print(
            rules_df.groupby(["source", "segment"]).head(3)[[
                "source", "segment", "antecedent_code", "consequent_code", "support_pct", "confidence_pct", "lift"
            ]].to_string(index=False)
        )

    print("\n=== [DIRECTION 1] TOP GATEWAY PRODUCTS FOR SINGLE-PURCHASE (F=1) REPURCHASE ===")
    print(gw_df[["StockCode", "Description", "f1_buyers", "repurchase_rate_90d_pct", "baseline_f1_repurchase_pct", "lift_vs_f1_avg"]].head(8).to_string(index=False))
    print(f"\nCompleted Direction 1 pipeline in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
