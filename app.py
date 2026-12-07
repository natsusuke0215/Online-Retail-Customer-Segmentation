"""Interactive Streamlit Dashboard for Online Retail Customer Segmentation (Group 29)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from retail_segmentation.dashboard_data import (  # noqa: E402
    MODELS,
    load_phase_bundle,
    lookup_customer,
    simulate_budget_policies,
)

MODEL_DISPLAY = {
    "kmeans": "K-Means (k=4)",
    "agglomerative": "Agglomerative (Ward, k=4)",
    "dbscan": "DBSCAN (eps=0.45, ms=8)",
    "dbscan_vip_aware": "DBSCAN (VIP-Aware Noise)",
    "gmm": "GMM (Full, k=4, n_init=10)",
    "top_monetary": "Baseline: Top Monetary",
    "rfm_score": "Baseline: RFM Score",
}

CLUSTER_COLORS = [
    "#2563eb", "#14b8a6", "#f59e0b", "#8b5cf6", "#ec4899", "#06b6d4", "#84cc16", "#f97316"
]

st.set_page_config(
    page_title="Phân khúc Khách hàng Online Retail — Nhóm 29",
    page_icon="🛒",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def get_bundle(phase: str) -> dict:
    return load_phase_bundle(ROOT, phase)


def _format_cluster_label(val: object) -> str:
    s = str(val)
    return "Noise (-1)" if s in {"-1", "-1.0"} else f"Cụm {s}"


def main() -> None:
    st.title("🛒 Phân khúc Khách hàng Online Retail & Kiểm định 90 ngày (Nhóm 29)")
    st.caption(
        "So sánh K-Means, Agglomerative Clustering, DBSCAN và Gaussian Mixture Model (GMM) "
        "trên không gian RFM chuẩn hóa theo thiết kế out-of-time không rò rỉ dữ liệu tương lai."
    )

    with st.sidebar:
        st.header("Cấu hình Dữ liệu")
        phase = st.radio(
            "Chọn Snapshot thời gian:",
            options=["final", "development"],
            format_func=lambda p: (
                "Final (trước 2011-09-01 → 90 ngày cuối)"
                if p == "final"
                else "Development (trước 2011-06-01 → 90 ngày giữa)"
            ),
            index=0,
        )
        st.markdown("---")
        st.info(
            "**Lưu ý phương pháp luận:**\n"
            "- Toàn bộ mô hình chỉ fit trên đặc trưng quá khứ `log1p(RFM)` + `StandardScaler`.\n"
            "- Tỷ lệ mua lại và doanh thu 90 ngày sau là **đo lường quan sát out-of-time**, "
            "không phải causal uplift/ROI do chưa có can thiệp A/B test.\n"
            "- DBSCAN mặc định xếp Noise (`-1`) cuối cùng; chế độ `VIP-Aware` tách riêng khách "
            "Noise có `Monetary ≥ P90` & `Frequency ≥ 5` (chỉ dùng dữ liệu quá khứ)."
        )

    bundle = get_bundle(phase)
    df = bundle["customers"]
    tables = bundle["tables"]

    # Top KPI summary strip
    total_customers = len(df)
    rep_rate = float(df["repurchased_in_90d"].mean())
    total_fut_rev = float(df["future_revenue"].sum())
    default_sim = simulate_budget_policies(bundle, 0.15)
    best_model_row = (
        default_sim.loc[~default_sim["rule"].isin(["top_monetary", "rfm_score"])]
        .sort_values("future_revenue_share", ascending=False)
        .iloc[0]
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số khách hàng hợp lệ", f"{total_customers:,}")
    c2.metric("Tỷ lệ mua lại 90 ngày (toàn tập)", f"{rep_rate:.2%}")
    c3.metric("Tổng doanh thu 90 ngày (£)", f"£{total_fut_rev:,.2f}")
    c4.metric(
        "Top-15% Capture tốt nhất (Mô hình)",
        f"{best_model_row['future_revenue_share']:.2%}",
        delta=best_model_row["rule"].replace("_cluster_priority", ""),
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 So sánh 4 Mô hình & Độ tin cậy",
        "🌐 Không gian RFM 3D & PCA 2D",
        "🔍 Tra cứu CustomerID",
        "🎯 Mô phỏng Ngân sách Chăm sóc",
        "🚀 Nâng cao: RFM+, Dịch chuyển & Giỏ hàng",
    ])

    # ------------------------------------------------------------------
    # TAB 1: MODEL COMPARISON, BOOTSTRAP CI & ARI SENSITIVITY
    # ------------------------------------------------------------------
    with tab1:
        st.subheader(f"1. Chỉ số Nội tại & Hiệu quả Chính sách Top-15% ({phase.upper()})")
        col_left, col_right = st.columns([1.05, 1.0])

        with col_left:
            if "model_comparison" in tables:
                mc = tables["model_comparison"].copy()
                mc_display = mc[[
                    "model", "n_clusters", "noise_customers", "noise_fraction",
                    "silhouette", "davies_bouldin", "calinski_harabasz", "runtime_seconds"
                ]].copy()
                mc_display["noise_fraction"] = (mc_display["noise_fraction"] * 100).round(2)
                mc_display.columns = [
                    "Mô hình", "Số cụm", "Số Noise", "Noise (%)",
                    "Silhouette (↑)", "Davies-Bouldin (↓)", "Calinski-Harabasz (↑)", "Runtime (s)"
                ]
                st.markdown("**Chỉ số hình học nội tại (trên không gian chuẩn hóa; DBSCAN loại trừ Noise -1)**")
                st.dataframe(mc_display, width="stretch", hide_index=True)

            st.markdown("**Kết quả Chọn Top-15% khách hàng theo cụm vs Baseline đơn giản**")
            pol_show = default_sim[[
                "rule", "selected_customers", "selected_repurchase_rate",
                "selected_future_revenue", "future_revenue_share"
            ]].copy()
            pol_show["selected_repurchase_rate"] = (pol_show["selected_repurchase_rate"] * 100).round(2)
            pol_show["future_revenue_share"] = (pol_show["future_revenue_share"] * 100).round(2)
            pol_show.columns = ["Quy tắc", "Số khách chọn", "Mua lại 90d (%)", "Doanh thu 90d (£)", "Tỷ trọng DT (%)"]
            st.dataframe(pol_show, width="stretch", hide_index=True)

        with col_right:
            plot_df = default_sim.copy()
            plot_df["label"] = plot_df["rule"].str.replace("_cluster_priority", "", regex=False).map(
                lambda x: MODEL_DISPLAY.get(x, x)
            )
            plot_df["revenue_pct"] = plot_df["future_revenue_share"] * 100
            plot_df["repurchase_pct"] = plot_df["selected_repurchase_rate"] * 100
            fig_bar = px.bar(
                plot_df,
                x="label",
                y=["revenue_pct", "repurchase_pct"],
                barmode="group",
                labels={"value": "Phần trăm (%)", "label": "Phương pháp", "variable": "Chỉ số"},
                title=f"Top-15% Doanh thu & Tỷ lệ mua lại 90 ngày ({phase.upper()})",
                color_discrete_sequence=["#2563eb", "#14b8a6"],
            )
            fig_bar.update_layout(height=420, legend_title_text="")
            st.plotly_chart(fig_bar, width="stretch")

        if "bootstrap_ci" in tables:
            st.markdown("---")
            st.subheader("2. Kiểm định Độ tin cậy Thống kê (Bootstrap 1.000 lần — Khoảng tin cậy 95%)")
            bci = tables["bootstrap_ci"].copy()
            base_choice = st.selectbox(
                "So sánh với Baseline:",
                options=["top_monetary", "rfm_score"],
                format_func=lambda b: "Top Monetary (chọn 15% theo Monetary quá khứ)" if b == "top_monetary" else "RFM Score (tổng điểm ngũ phân vị R+F+M)",
            )
            sub_ci = bci.loc[bci["baseline"] == base_choice].copy()
            c_b1, c_b2 = st.columns([1.15, 0.95])
            with c_b1:
                st.dataframe(
                    sub_ci[[
                        "model", "diff_revenue_pp", "revenue_ci95_low_pp", "revenue_ci95_high_pp",
                        "revenue_p_value", "revenue_sig_95",
                        "diff_repurchase_pp", "repurchase_ci95_low_pp", "repurchase_ci95_high_pp",
                    ]],
                    width="stretch",
                    hide_index=True,
                )
            with c_b2:
                fig_ci = go.Figure()
                fig_ci.add_trace(
                    go.Scatter(
                        x=sub_ci["diff_revenue_pp"],
                        y=sub_ci["model"],
                        error_x=dict(
                            type="data",
                            symmetric=False,
                            array=sub_ci["revenue_ci95_high_pp"] - sub_ci["diff_revenue_pp"],
                            arrayminus=sub_ci["diff_revenue_pp"] - sub_ci["revenue_ci95_low_pp"],
                        ),
                        mode="markers",
                        marker=dict(size=10, color="#2563eb"),
                        name="Δ Revenue Share (pp)",
                    )
                )
                fig_ci.add_vline(x=0, line_dash="dash", line_color="#dc2626")
                fig_ci.update_layout(
                    title=f"95% Bootstrap CI: Chênh lệch Tỷ trọng DT vs {base_choice} (pp)",
                    xaxis_title="Chênh lệch (điểm phần trăm)",
                    height=340,
                )
                st.plotly_chart(fig_ci, width="stretch")

        if "sensitivity_ari" in tables and "cross_model_ari" in tables:
            st.markdown("---")
            st.subheader("3. Phân tích Độ nhạy Tiền xử lý & Đồng thuận giữa 4 Mô hình (ARI)")
            c_s1, c_s2 = st.columns([1.2, 0.8])
            with c_s1:
                sens = tables["sensitivity_ari"].copy()
                sens_piv = sens.pivot(index="model", columns="scenario", values="ari_vs_baseline").reset_index()
                fig_sens = px.bar(
                    sens,
                    x="model",
                    y="ari_vs_baseline",
                    color="scenario",
                    barmode="group",
                    range_y=[0, 1.08],
                    title="ARI khi thay đổi Scaler (RobustScaler) hoặc Quy tắc Làm sạch (Dòng trùng / Mã phí)",
                    labels={"ari_vs_baseline": "ARI so với Baseline", "model": "Mô hình", "scenario": "Kịch bản"},
                )
                fig_sens.add_hline(y=0.80, line_dash="dot", line_color="#dc2626")
                st.plotly_chart(fig_sens, width="stretch")
            with c_s2:
                cross = tables["cross_model_ari"].set_index("model")[MODELS]
                fig_heat = px.imshow(
                    cross,
                    text_auto=".3f",
                    color_continuous_scale="Blues",
                    zmin=0,
                    zmax=1,
                    title="Ma trận Đồng thuận ARI giữa 4 Thuật toán",
                )
                st.plotly_chart(fig_heat, width="stretch")

    # ------------------------------------------------------------------
    # TAB 2: 3D RFM & PCA 2D VISUALIZATION
    # ------------------------------------------------------------------
    with tab2:
        st.subheader(f"Khám phá Phân cụm trên Không gian RFM 3D & PCA 2D ({phase.upper()})")
        ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 1])
        with ctrl1:
            selected_model = st.selectbox(
                "Chọn thuật toán:",
                options=MODELS,
                format_func=lambda m: MODEL_DISPLAY.get(m, m),
            )
        with ctrl2:
            space_mode = st.radio(
                "Không gian hiển thị:",
                options=["PCA 2D", "RFM Standardized 3D", "log1p(RFM) 3D"],
                horizontal=True,
            )
        with ctrl3:
            color_mode = "Nhãn cụm"
            if selected_model == "gmm" and "max_prob" in df.columns:
                color_mode = st.radio(
                    "Chế độ tô màu (GMM Soft):",
                    options=["Nhãn cụm", "Độ chắc chắn P(max)"],
                    horizontal=True,
                )

        cluster_col = f"{selected_model}_cluster"
        vis_df = df.copy()
        vis_df["Nhãn"] = vis_df[cluster_col].map(_format_cluster_label)
        ev = bundle["pca_variance_ratio"]

        hover_cols = {
            "CustomerID": True,
            "Recency": True,
            "Frequency": True,
            "Monetary": ":.2f",
            "future_revenue": ":.2f",
            "repurchased_in_90d": True,
        }

        if space_mode == "PCA 2D":
            if color_mode == "Độ chắc chắn P(max)":
                fig = px.scatter(
                    vis_df,
                    x="PCA1",
                    y="PCA2",
                    color="max_prob",
                    color_continuous_scale="Viridis",
                    hover_data=hover_cols,
                    title=f"{MODEL_DISPLAY[selected_model]} — PCA 2D & Xác suất hậu nghiệm GMM (Tổng phương sai: {ev.sum():.1%})",
                    labels={"PCA1": f"PC1 ({ev[0]:.1%})", "PCA2": f"PC2 ({ev[1]:.1%})"},
                    opacity=0.72,
                )
            else:
                fig = px.scatter(
                    vis_df,
                    x="PCA1",
                    y="PCA2",
                    color="Nhãn",
                    color_discrete_map={"Noise (-1)": "#dc2626"},
                    color_discrete_sequence=CLUSTER_COLORS,
                    hover_data=hover_cols,
                    title=f"{MODEL_DISPLAY[selected_model]} — Trực quan hóa PCA 2D (Tổng phương sai: {ev.sum():.1%})",
                    labels={"PCA1": f"PC1 ({ev[0]:.1%})", "PCA2": f"PC2 ({ev[1]:.1%})"},
                    opacity=0.68,
                )
            fig.update_traces(marker=dict(size=6))
        else:
            if space_mode == "RFM Standardized 3D":
                x_c, y_c, z_c = "Recency_scaled", "Frequency_scaled", "Monetary_scaled"
                title_3d = f"{MODEL_DISPLAY[selected_model]} — Không gian RFM Chuẩn hóa 3D"
            else:
                vis_df["log1p_R"] = np.log1p(vis_df["Recency"])
                vis_df["log1p_F"] = np.log1p(vis_df["Frequency"])
                vis_df["log1p_M"] = np.log1p(vis_df["Monetary"])
                x_c, y_c, z_c = "log1p_R", "log1p_F", "log1p_M"
                title_3d = f"{MODEL_DISPLAY[selected_model]} — Không gian log1p(RFM) 3D"

            fig = px.scatter_3d(
                vis_df,
                x=x_c,
                y=y_c,
                z=z_c,
                color="max_prob" if color_mode == "Độ chắc chắn P(max)" else "Nhãn",
                color_continuous_scale="Viridis" if color_mode == "Độ chắc chắn P(max)" else None,
                color_discrete_map={"Noise (-1)": "#dc2626"} if color_mode != "Độ chắc chắn P(max)" else None,
                color_discrete_sequence=CLUSTER_COLORS,
                hover_data=hover_cols,
                title=title_3d,
                opacity=0.68,
            )
            fig.update_traces(marker=dict(size=3.5))

        fig.update_layout(height=580)
        st.plotly_chart(fig, width="stretch")

        # Cluster profile summary table for selected model
        st.markdown(f"**Hồ sơ đặc trưng quá khứ & kết quả 90 ngày sau theo cụm ({MODEL_DISPLAY[selected_model]})**")
        prof = (
            vis_df.groupby(cluster_col, dropna=False)
            .agg(
                Khách_hàng=("CustomerID", "size"),
                Recency_median=("Recency", "median"),
                Frequency_median=("Frequency", "median"),
                Monetary_median=("Monetary", "median"),
                Tỷ_lệ_mua_lại_90d=("repurchased_in_90d", "mean"),
                Tổng_DT_90d=("future_revenue", "sum"),
                DT_TB_90d=("future_revenue", "mean"),
            )
            .reset_index()
        )
        prof["Tỷ_lệ_mua_lại_90d"] = (prof["Tỷ_lệ_mua_lại_90d"] * 100).round(2)
        prof["Tỷ_trọng_DT_90d (%)"] = (prof["Tổng_DT_90d"] / prof["Tổng_DT_90d"].sum() * 100).round(2)
        prof["Tổng_DT_90d"] = prof["Tổng_DT_90d"].round(2)
        prof["DT_TB_90d"] = prof["DT_TB_90d"].round(2)
        prof[cluster_col] = prof[cluster_col].map(_format_cluster_label)
        st.dataframe(prof.rename(columns={cluster_col: "Cụm"}), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: CUSTOMERID LOOKUP & 4-MODEL COMPARISON
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Tra cứu Khách hàng cụ thể & Đối chiếu Nhãn giữa 4 Thuật toán")

        # Identify illustrative sample CustomerIDs
        vip_noise_candidates = df.loc[df.get("dbscan_vip_aware_cluster", "") == "VIP_NOISE", "CustomerID"].tolist()
        uncertain_gmm_candidates = (
            df.loc[df["max_prob"] < 0.70, "CustomerID"].tolist() if "max_prob" in df.columns else []
        )
        champion_candidates = df.sort_values("Monetary", ascending=False)["CustomerID"].head(5).tolist()
        one_timer_candidates = df.loc[df["Frequency"] == 1, "CustomerID"].head(5).tolist()

        if "selected_cid" not in st.session_state or st.session_state["selected_cid"] not in set(df["CustomerID"]):
            st.session_state["selected_cid"] = str(champion_candidates[0])

        q1, q2, q3, q4 = st.columns(4)
        if q1.button("👑 Mẫu VIP hàng đầu") and champion_candidates:
            st.session_state["selected_cid"] = str(champion_candidates[0])
        if q2.button("💎 Mẫu VIP trong Noise DBSCAN") and vip_noise_candidates:
            st.session_state["selected_cid"] = str(vip_noise_candidates[0])
        if q3.button("⚖️ Mẫu ranh giới GMM (<70%)") and uncertain_gmm_candidates:
            st.session_state["selected_cid"] = str(uncertain_gmm_candidates[0])
        if q4.button("🛍️ Mẫu mua 1 lần (F=1)") and one_timer_candidates:
            st.session_state["selected_cid"] = str(one_timer_candidates[0])

        search_id = st.selectbox(
            "Chọn hoặc nhập CustomerID:",
            options=df["CustomerID"].tolist(),
            index=df["CustomerID"].tolist().index(st.session_state["selected_cid"]),
        )
        st.session_state["selected_cid"] = str(search_id)

        info = lookup_customer(bundle, search_id)
        if info:
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Recency (ngày)", f"{info['Recency']:.0f}")
            m2.metric("Frequency (hóa đơn)", f"{info['Frequency']}")
            m3.metric("Monetary quá khứ (£)", f"£{info['Monetary']:,.2f}")
            m4.metric("Quốc gia", info["PrimaryCountry"])
            m5.metric("Mua lại trong 90d?", "Có" if info["repurchased_in_90d"] else "Không")
            m6.metric("Doanh thu 90d sau (£)", f"£{info['future_revenue']:,.2f}")

            st.markdown("#### Nhãn phân khúc trên 4 thuật toán")
            comp_rows = []
            for m in MODELS:
                lbl = info["clusters"].get(m, "N/A")
                note = ""
                if m == "dbscan" and lbl == "-1":
                    note = (
                        "VIP-Noise ngoại lệ chi tiêu cao!"
                        if info["dbscan_vip_aware"] == "VIP_NOISE"
                        else "Điểm mật độ thưa (Nhiễu)"
                    )
                elif m == "gmm" and info["gmm_max_prob"] is not None:
                    note = f"Độ chắc chắn max P = {info['gmm_max_prob']:.2%}"
                comp_rows.append({
                    "Thuật toán": MODEL_DISPLAY.get(m, m),
                    "Nhãn cụm gán": _format_cluster_label(lbl),
                    "Ghi chú chuyên biệt": note or "Phân cụm chuẩn theo hồ sơ RFM",
                })
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

            if info["gmm_probs"]:
                prob_items = pd.DataFrame([
                    {"Cụm GMM": f"Cụm {k.split('_')[-1]}", "Xác suất hậu nghiệm": v}
                    for k, v in sorted(info["gmm_probs"].items())
                ])
                fig_prob = px.bar(
                    prob_items,
                    x="Cụm GMM",
                    y="Xác suất hậu nghiệm",
                    range_y=[0, 1.05],
                    text_auto=".1%",
                    title=f"Phân phối Xác suất Mềm GMM cho CustomerID {search_id} (Entropy = {info['gmm_entropy']:.3f})",
                    color_discrete_sequence=["#8b5cf6"],
                )
                fig_prob.update_layout(height=320)
                st.plotly_chart(fig_prob, width="stretch")

    # ------------------------------------------------------------------
    # TAB 4: BUDGET CAPACITY SIMULATOR
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Mô phỏng Chính sách Chọn Khách hàng theo Giới hạn Ngân sách Chăm sóc")
        cap_pct = st.slider(
            "Tỷ lệ khách hàng tối đa được tiếp cận (% quy mô tập khách hàng):",
            min_value=5,
            max_value=50,
            value=15,
            step=1,
        )
        sim_df = simulate_budget_policies(bundle, cap_pct / 100.0).copy()
        sim_df["Tên quy tắc"] = sim_df["rule"].str.replace("_cluster_priority", "", regex=False).map(
            lambda x: MODEL_DISPLAY.get(x, x)
        )
        sim_df["Tỷ lệ mua lại (%)"] = (sim_df["selected_repurchase_rate"] * 100).round(2)
        sim_df["Tỷ trọng DT 90d (%)"] = (sim_df["future_revenue_share"] * 100).round(2)

        s1, s2 = st.columns([1.05, 1.05])
        with s1:
            st.markdown(f"**Kết quả mô phỏng ở mức công suất {cap_pct}% ({int(sim_df['selected_customers'].iloc[0]):,} khách)**")
            st.dataframe(
                sim_df[["Tên quy tắc", "selected_customers", "Tỷ lệ mua lại (%)", "selected_future_revenue", "Tỷ trọng DT 90d (%)"]]
                .rename(columns={"selected_customers": "Số khách chọn", "selected_future_revenue": "Doanh thu 90d (£)"}),
                width="stretch",
                hide_index=True,
            )

        with s2:
            sweep_rows = []
            for frac in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
                tmp = simulate_budget_policies(bundle, frac)
                tmp["capacity_pct"] = int(frac * 100)
                sweep_rows.append(tmp)
            sweep_df = pd.concat(sweep_rows, ignore_index=True)
            sweep_df["Tên quy tắc"] = sweep_df["rule"].str.replace("_cluster_priority", "", regex=False).map(
                lambda x: MODEL_DISPLAY.get(x, x)
            )
            sweep_df["Tỷ trọng DT 90d (%)"] = sweep_df["future_revenue_share"] * 100
            fig_sweep = px.line(
                sweep_df,
                x="capacity_pct",
                y="Tỷ trọng DT 90d (%)",
                color="Tên quy tắc",
                markers=True,
                title="Đường cong Bao phủ Doanh thu 90 ngày theo Công suất Ngân sách (5% → 50%)",
                labels={"capacity_pct": "Ngân sách tiếp cận (% khách hàng)"},
            )
            fig_sweep.add_vline(x=cap_pct, line_dash="dash", line_color="#475569")
            st.plotly_chart(fig_sweep, width="stretch")

    # ------------------------------------------------------------------
    # TAB 5: DIRECTION 1 - RFM+ ABLATION, SANKEY MIGRATION & MARKET BASKET
    # ------------------------------------------------------------------
    with tab5:
        d1 = bundle.get("direction1", {})
        st.subheader("1. Ablation Study: RFM (3 đặc trưng) vs RFM+ (10 đặc trưng hành vi mở rộng)")
        if "ablation" in d1:
            abl = d1["ablation"]
            abl_fin = abl.loc[abl["phase"] == phase].copy()
            c_a1, c_a2 = st.columns([1.15, 0.95])
            with c_a1:
                st.dataframe(
                    abl_fin[[
                        "model", "feature_set", "n_clusters", "noise_pct", "silhouette",
                        "top15_repurchase_pct", "top15_revenue_share_pct", "ari_vs_rfm_3d",
                    ]],
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    "Kết luận thực nghiệm: Đưa cả 10 đặc trưng với trọng số bằng nhau vào Euclidean/GMM "
                    "làm các biến phi tiền tệ (NonUKShare, Tenure) lấn át tín hiệu R-F-M, giảm tỷ trọng DT 90d "
                    "(K-Means 60.6% -> 58.9%, GMM 60.8% -> 51.5%) và gây lời nguyền chiều dữ liệu lên DBSCAN."
                )
            with c_a2:
                fig_abl = px.bar(
                    abl_fin,
                    x="model",
                    y="top15_revenue_share_pct",
                    color="feature_set",
                    barmode="group",
                    title=f"Top-15% Tỷ trọng DT 90d: RFM 3D vs RFM+ 10D ({phase.upper()})",
                    labels={"top15_revenue_share_pct": "Tỷ trọng DT 90d (%)", "model": "Thuật toán"},
                    color_discrete_sequence=["#2563eb", "#f59e0b"],
                )
                st.plotly_chart(fig_abl, width="stretch")

        st.markdown("---")
        st.subheader("2. Biểu đồ Sankey Dịch chuyển Phân khúc (Development -> Final, N=3.314)")
        if "migration" in d1:
            mig = d1["migration"]
            mig_model = st.selectbox(
                "Chọn thuật toán theo dõi dịch chuyển:",
                options=MODELS,
                format_func=lambda m: MODEL_DISPLAY.get(m, m),
                key="sankey_model_select",
            )
            sub_mig = mig.loc[mig["model"] == mig_model].copy()
            src_labels = sorted(sub_mig["dev_segment"].unique().tolist())
            dst_labels = sorted(sub_mig["fin_segment"].unique().tolist())
            all_nodes = [f"Dev: {s}" for s in src_labels] + [f"Final: {d}" for d in dst_labels]
            src_idx = {s: i for i, s in enumerate(src_labels)}
            dst_idx = {d: len(src_labels) + i for i, d in enumerate(dst_labels)}

            fig_sankey = go.Figure(
                data=[
                    go.Sankey(
                        node=dict(
                            pad=16,
                            thickness=18,
                            line=dict(color="#1e293b", width=0.5),
                            label=all_nodes,
                            color=["#334155"] * len(src_labels) + ["#2563eb"] * len(dst_labels),
                        ),
                        link=dict(
                            source=[src_idx[s] for s in sub_mig["dev_segment"]],
                            target=[dst_idx[d] for d in sub_mig["fin_segment"]],
                            value=sub_mig["customers"].tolist(),
                            customdata=sub_mig[["transition_share_from_source_pct", "final_repurchase_rate_pct"]].to_numpy(),
                            hovertemplate="%{source.label} → %{target.label}<br>Số khách: %{value}<br>Tỷ lệ chuyển từ nguồn: %{customdata[0]}%<br>Mua lại 90d sau Final: %{customdata[1]}%<extra></extra>",
                        ),
                    )
                ]
            )
            fig_sankey.update_layout(height=420, title_text=f"Luồng dịch chuyển 2.716 khách cũ + 598 khách mới ({MODEL_DISPLAY.get(mig_model, mig_model)})")
            st.plotly_chart(fig_sankey, width="stretch")

        st.markdown("---")
        st.subheader("3. Khai phá Giỏ hàng & Sản phẩm Dẫn (Gateway Products) theo Cụm")
        if "top_products" in d1 and "association_rules" in d1 and "gateway_products" in d1:
            segs = sorted(d1["top_products"]["segment"].unique().tolist())
            chosen_seg = st.selectbox("Chọn phân khúc xem giỏ hàng (Final):", options=segs)
            c_m1, c_m2 = st.columns(2)
            with c_m1:
                st.markdown("**Top Sản phẩm bán chạy trong phân khúc**")
                tp = d1["top_products"].loc[d1["top_products"]["segment"] == chosen_seg, [
                    "rank", "StockCode", "Description", "support_pct", "total_qty", "revenue_gbp"
                ]]
                st.dataframe(tp, width="stretch", hide_index=True)
            with c_m2:
                st.markdown("**Luật kết hợp gợi ý Cross-Sell (Lift cao nhất)**")
                ar = d1["association_rules"].loc[d1["association_rules"]["segment"] == chosen_seg, [
                    "antecedent_code", "antecedent_desc", "consequent_code", "consequent_desc",
                    "support_pct", "confidence_pct", "lift",
                ]]
                st.dataframe(ar, width="stretch", hide_index=True)

            st.markdown("**Sản phẩm Dẫn (Gateway Products) kích hoạt khách mua 1 lần (F=1) quay lại trong 90 ngày**")
            gw = d1["gateway_products"][[
                "StockCode", "Description", "f1_buyers", "repurchased_buyers",
                "repurchase_rate_90d_pct", "baseline_f1_repurchase_pct", "lift_vs_f1_avg",
            ]]
            st.dataframe(gw, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
