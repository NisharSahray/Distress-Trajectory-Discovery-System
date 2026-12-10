"""Distress Trajectory Discovery System — Interactive Streamlit Dashboard.

Modern, high-contrast light-theme analytics dashboard with dark navy navigation,
clean Plotly visualizations (zero label overlap), concise insights, and live
individual trajectory assignment using the fitted StandardScaler & K-Means model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from model import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODELS_DIR,
    N_CLUSTERS,
    N_WEEKS,
    RANDOM_SEED,
    WEEK_COLUMNS,
    center_trajectories,
    compute_baseline_comparison,
    compute_earliest_separable_timepoint,
    compute_outcome_analysis,
    describe_clusters,
    load_dataset,
    load_saved_models,
    predict_individual_trajectory,
    train_clustering_pipeline,
)

# ---------------------------------------------------------------------------
# Page Configuration & High-Contrast CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Distress Trajectory Discovery System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* Force consistent light canvas & dark slate typography */
html, body, .stApp {
    background-color: #F4F6FB !important;
    color: #0F172A !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
}

#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: rgba(244, 246, 251, 0.9) !important;
    backdrop-filter: blur(8px);
}

/* Main block spacing */
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
    max-width: 1320px;
}

/* Dark Navy Sidebar with crisp high-contrast white text */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B132B 0%, #162244 100%) !important;
    border-right: 1px solid #1E293B;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] * {
    color: #F1F5F9 !important;
}
section[data-testid="stSidebar"] hr {
    border-color: rgba(255, 255, 255, 0.14) !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background-color: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 10px !important;
    padding: 0.55rem 0.85rem !important;
    margin-bottom: 0.4rem !important;
    transition: background 0.15s ease, border-color 0.15s ease;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background-color: rgba(99, 102, 241, 0.25) !important;
    border-color: rgba(165, 180, 252, 0.55) !important;
}

/* Ensure main area labels, metrics & widgets always use dark slate text */
section[data-testid="stMain"] [data-testid="stMetricValue"] {
    color: #0F172A !important;
    font-weight: 700 !important;
}
section[data-testid="stMain"] [data-testid="stMetricLabel"] p {
    color: #475569 !important;
    font-weight: 600 !important;
}
section[data-testid="stMain"] label p,
section[data-testid="stMain"] .stRadio label span,
section[data-testid="stMain"] .stCaptionContainer p {
    color: #0F172A !important;
}

/* Native Streamlit bordered containers styled as crisp white cards */
section[data-testid="stMain"] div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 14px !important;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04) !important;
    padding: 0.9rem 1.1rem !important;
}

/* Primary & secondary buttons */
button[kind="primary"] {
    background: linear-gradient(135deg, #4F46E5 0%, #6366F1 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}
button[kind="primary"] p {
    color: #FFFFFF !important;
}
button[kind="secondary"] {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}
button[kind="secondary"] p {
    color: #0F172A !important;
}

/* Hero Banner */
.hero-header {
    background: linear-gradient(135deg, #0B132B 0%, #1C2541 55%, #312E81 100%);
    padding: 1.35rem 1.75rem;
    border-radius: 16px;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 25px -8px rgba(15, 23, 42, 0.25);
    border: 1px solid rgba(129, 140, 248, 0.28);
}
.hero-badge {
    display: inline-block;
    background: rgba(129, 140, 248, 0.22);
    border: 1px solid rgba(199, 210, 254, 0.45);
    color: #E0E7FF !important;
    padding: 0.18rem 0.65rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 0.45rem;
}
.hero-title {
    font-size: 1.65rem;
    font-weight: 700;
    margin: 0;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
}
.hero-subtitle {
    font-size: 0.93rem;
    color: #CBD5E1 !important;
    margin: 0.25rem 0 0 0;
}

/* KPI Metric Cards */
.kpi-card {
    background: #FFFFFF;
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    border: 1px solid #E2E8F0;
    border-top: 4px solid #4F46E5;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
}
.kpi-card.blue { border-top-color: #2563EB; }
.kpi-card.purple { border-top-color: #7C3AED; }
.kpi-card.teal { border-top-color: #0D9488; }
.kpi-label {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B !important;
    margin-bottom: 0.3rem;
}
.kpi-value {
    font-size: 1.7rem;
    font-weight: 700;
    color: #0F172A !important;
    line-height: 1.15;
}
.kpi-sub {
    font-size: 0.80rem;
    color: #475569 !important;
    margin-top: 0.28rem;
}

/* Section & Chart Cards */
.section-card {
    background: #FFFFFF;
    border-radius: 14px;
    padding: 1.15rem 1.35rem;
    border: 1px solid #E2E8F0;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    margin-bottom: 1rem;
}
.section-card h4 {
    margin: 0 0 0.45rem 0;
    color: #0F172A !important;
    font-size: 1.02rem;
    font-weight: 700;
}
.section-card p, .section-card li {
    color: #334155 !important;
    font-size: 0.90rem;
    line-height: 1.5;
}
.chart-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #0F172A !important;
    margin-bottom: 0.25rem;
}
.page-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #0F172A !important;
    margin: 0.15rem 0 0.85rem 0;
}

/* Cluster Cards */
.cluster-card {
    background: #FFFFFF;
    border-radius: 14px;
    padding: 1.05rem 1.15rem;
    border: 1px solid #E2E8F0;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    height: 100%;
}
.cluster-pill {
    display: inline-block;
    padding: 0.16rem 0.58rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    color: #FFFFFF !important;
    margin-bottom: 0.4rem;
}

/* Pipeline Steps Strip */
.step-chip {
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    border-radius: 10px;
    padding: 0.65rem 0.8rem;
    text-align: center;
}
.step-chip-num {
    font-size: 0.70rem;
    font-weight: 700;
    color: #4F46E5 !important;
    text-transform: uppercase;
}
.step-chip-txt {
    font-size: 0.84rem;
    font-weight: 600;
    color: #1E1B4B !important;
    margin-top: 0.15rem;
}

/* Prediction Result Banner */
.result-banner {
    background: #FFFFFF;
    border-radius: 14px;
    padding: 1.1rem 1.35rem;
    border: 1px solid #E2E8F0;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    margin-bottom: 0.9rem;
}

/* Disclaimer Footer */
.disclaimer-box {
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    border-left: 4px solid #4F46E5;
    border-radius: 10px;
    padding: 0.8rem 1.05rem;
    color: #1E1B4B !important;
    font-size: 0.83rem;
    margin-top: 1.25rem;
}
.disclaimer-box strong {
    color: #1E1B4B !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Data & Pre-Trained Model Loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained K-Means model...")
def get_pipeline_artifacts():
    """Load dataset and persisted StandardScaler + KMeans artifacts."""
    scaler_file = DEFAULT_MODELS_DIR / "scaler.pkl"
    kmeans_file = DEFAULT_MODELS_DIR / "kmeans_model.pkl"
    if not DEFAULT_DATA_PATH.exists():
        from generate_data import generate_dataset
        generate_dataset(output_path=DEFAULT_DATA_PATH)

    if not scaler_file.exists() or not kmeans_file.exists():
        return train_clustering_pipeline(save_models=True)

    df = load_dataset(DEFAULT_DATA_PATH).copy()
    scaler, kmeans = load_saved_models(DEFAULT_MODELS_DIR)

    weekly_raw = df[WEEK_COLUMNS].to_numpy(dtype=float)
    weekly_centered, row_means = center_trajectories(weekly_raw)
    weekly_scaled = scaler.transform(weekly_centered)
    cluster_ids = kmeans.predict(weekly_scaled)
    sil_score = float(silhouette_score(weekly_scaled, cluster_ids))
    cluster_info = describe_clusters(df, cluster_ids, scaler, kmeans)

    df["cluster_id"] = cluster_ids
    df["cluster_name"] = df["cluster_id"].map(lambda c: cluster_info[c]["name"])
    df["mean_distress"] = np.round(row_means.ravel(), 2)

    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    pca_coords = pca.fit_transform(weekly_scaled)
    df["pca_1"] = pca_coords[:, 0]
    df["pca_2"] = pca_coords[:, 1]

    return {
        "df": df,
        "scaler": scaler,
        "kmeans": kmeans,
        "pca_explained_variance": pca.explained_variance_ratio_,
        "silhouette_score": sil_score,
        "cluster_info": cluster_info,
        "weekly_raw": weekly_raw,
    }


@st.cache_data(show_spinner=False)
def get_secondary_analyses(_df: pd.DataFrame, _weekly_raw: np.ndarray, _cluster_info: dict):
    """Compute post-clustering outcome, earliest timepoint, and baseline analyses."""
    return (
        compute_outcome_analysis(_df, _cluster_info),
        compute_earliest_separable_timepoint(_weekly_raw),
        compute_baseline_comparison(_df, _cluster_info),
    )


artifacts = get_pipeline_artifacts()
df = artifacts["df"]
scaler = artifacts["scaler"]
kmeans = artifacts["kmeans"]
cluster_info = artifacts["cluster_info"]
silhouette_val = artifacts["silhouette_score"]
pca_var = artifacts["pca_explained_variance"]
weekly_raw = artifacts["weekly_raw"]

outcome_res, earliest_res, baseline_res = get_secondary_analyses(df, weekly_raw, cluster_info)

CLUSTER_COLOR_MAP = {info["name"]: info["color"] for info in cluster_info.values()}
WEEK_LABELS = [f"W{i}" for i in range(1, N_WEEKS + 1)]
DISCLAIMER_TEXT = (
    "This project uses synthetic data for educational and academic demonstration purposes only. "
    "It is not a medical diagnostic tool and must not be used for clinical decisions or "
    "individual mental health assessment."
)


def apply_clean_layout(fig: go.Figure, height: int = 380, legend_bottom: bool = True) -> go.Figure:
    """Apply uniform clean light Plotly styling with zero title/legend overlap."""
    layout_kwargs = dict(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", size=12),
        height=height,
        margin=dict(l=45, r=20, t=20, b=88 if legend_bottom else 40),
        xaxis=dict(gridcolor="#E2E8F0", linecolor="#CBD5E1", tickfont=dict(color="#334155")),
        yaxis=dict(gridcolor="#E2E8F0", linecolor="#CBD5E1", tickfont=dict(color="#334155")),
    )
    if legend_bottom:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="top",
            y=-0.24,
            xanchor="center",
            x=0.5,
            font=dict(color="#0F172A", size=11),
        )
    fig.update_layout(**layout_kwargs)
    return fig


def render_hero():
    st.markdown(
        """
        <div class="hero-header">
            <div class="hero-badge">Unsupervised Machine Learning • K-Means (k = 4)</div>
            <h1 class="hero-title">Distress Trajectory Discovery System</h1>
            <p class="hero-subtitle">Unsupervised Machine Learning for Understanding Distress Patterns Over Time.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer():
    st.markdown(
        f'<div class="disclaimer-box"><strong>Academic Disclaimer:</strong> {DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
PAGES = [
    "Overview",
    "Dataset Explorer",
    "Trajectory Discovery",
    "Analyze Individual Trajectory",
    "Outcome Analysis",
    "Earliest Separable Timepoint",
    "Baseline Comparison",
    "About the Project",
]

with st.sidebar:
    st.markdown("## Navigation")
    selected_page = st.radio("Sections", PAGES, label_visibility="collapsed")
    st.markdown("---")
    st.markdown(
        f"""
        <div style="font-size:0.82rem; line-height:1.65;">
            <strong>Cohort:</strong> {len(df)} individuals<br>
            <strong>Window:</strong> {N_WEEKS} weeks (0–10)<br>
            <strong>Clusters:</strong> {N_CLUSTERS} trajectory shapes<br>
            <strong>Silhouette:</strong> {silhouette_val:.3f}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption("Synthetic Academic Demo")

render_hero()


# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------------------------
if selected_page == "Overview":
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="kpi-card blue"><div class="kpi-label">Total Individuals</div><div class="kpi-value">{len(df)}</div><div class="kpi-sub">Synthetic cohort (ages 18–80)</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="kpi-card purple"><div class="kpi-label">Discovered Clusters</div><div class="kpi-value">{N_CLUSTERS}</div><div class="kpi-sub">K-Means trajectory shapes</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="kpi-card teal"><div class="kpi-label">Observation Weeks</div><div class="kpi-value">{N_WEEKS}</div><div class="kpi-sub">Weekly distress scores (0–10)</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Silhouette Score</div><div class="kpi-value">{silhouette_val:.3f}</div><div class="kpi-sub">Strong cluster separation</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # Compact Pipeline Strip
    steps = [
        ("Step 1", "8 Weekly Scores"),
        ("Step 2", "Mean-Centering"),
        ("Step 3", "StandardScaler"),
        ("Step 4", "K-Means (k = 4)"),
        ("Step 5", "Shape Insights"),
    ]
    step_cols = st.columns(5)
    for col, (num, label) in zip(step_cols, steps):
        with col:
            st.markdown(
                f'<div class="step-chip"><div class="step-chip-num">{num}</div><div class="step-chip-txt">{label}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([0.95, 1.25])
    with col_left:
        st.markdown(
            """
            <div class="section-card">
                <h4>Problem & Objective</h4>
                <p><strong>Problem:</strong> A single current distress score hides whether someone is improving, worsening, or fluctuating.</p>
                <p style="margin-bottom:0;"><strong>Goal:</strong> Group individuals by their 8-week <em>trajectory shape</em> so support matches the path over time, not just one snapshot.</p>
            </div>
            <div class="section-card">
                <h4>Key Highlights</h4>
                <ul style="margin-bottom:0; padding-left:1.1rem;">
                    <li>Trains solely on centered 8-week scores (no age or outcome leakage).</li>
                    <li>Separates simulated follow-up outcomes by <strong>51.96 points</strong> (η² = 0.917).</li>
                    <li>Outperforms Week-8 quantile grouping (η² = 0.917 vs. 0.617).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Discovered 8-Week Cluster Trajectories</div>', unsafe_allow_html=True)
            fig_ov = go.Figure()
            for cid, info in sorted(cluster_info.items()):
                fig_ov.add_trace(
                    go.Scatter(
                        x=WEEK_LABELS,
                        y=info["raw_avg_trajectory"],
                        mode="lines+markers",
                        name=f"{info['name']} ({info['size']})",
                        line=dict(color=info["color"], width=3),
                        marker=dict(size=7),
                    )
                )
            apply_clean_layout(fig_ov, height=320, legend_bottom=True)
            fig_ov.update_yaxes(title="Distress Score (0–10)", range=[0, 10])
            fig_ov.update_xaxes(title="Week")
            st.plotly_chart(fig_ov, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 2: DATASET EXPLORER
# ---------------------------------------------------------------------------
elif selected_page == "Dataset Explorer":
    st.markdown('<div class="page-title">Dataset Explorer</div>', unsafe_allow_html=True)

    f1, f2, f3 = st.columns([1.3, 1.1, 0.9])
    with f1:
        cluster_filter = st.multiselect(
            "Filter by Cluster",
            options=sorted(df["cluster_name"].unique()),
            default=sorted(df["cluster_name"].unique()),
        )
    filtered_df = df[df["cluster_name"].isin(cluster_filter)] if cluster_filter else df
    with f2:
        selected_id = st.selectbox("Inspect Individual", options=filtered_df["individual_id"].tolist())
    with f3:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="distress_trajectory_data.csv",
            mime="text/csv",
            width="stretch",
        )

    ind_row = df[df["individual_id"] == selected_id].iloc[0]
    ind_scores = [float(ind_row[c]) for c in WEEK_COLUMNS]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Individual", selected_id)
    m2.metric("Age", f"{int(ind_row['age'])} yrs")
    m3.metric("8-Week Mean", f"{ind_row['mean_distress']:.2f} / 10")
    m4.metric("Cluster", ind_row["cluster_name"])

    col_chart, col_scores = st.columns([1.65, 1.0])
    with col_chart:
        with st.container(border=True):
            st.markdown(f'<div class="chart-title">Weekly Trajectory — {selected_id}</div>', unsafe_allow_html=True)
            fig_ind = go.Figure()
            fig_ind.add_trace(
                go.Scatter(
                    x=WEEK_LABELS,
                    y=ind_scores,
                    mode="lines+markers",
                    name=selected_id,
                    line=dict(color="#4F46E5", width=3.5),
                    marker=dict(size=9),
                )
            )
            fig_ind.add_hline(
                y=float(ind_row["mean_distress"]),
                line_dash="dash",
                line_color="#64748B",
                annotation_text=f"Mean: {ind_row['mean_distress']:.2f}",
                annotation_position="top left",
            )
            apply_clean_layout(fig_ind, height=310, legend_bottom=False)
            fig_ind.update_yaxes(title="Distress (0–10)", range=[0, 10.5])
            fig_ind.update_xaxes(title="Week")
            st.plotly_chart(fig_ind, width="stretch")

    with col_scores:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Weekly Scores</div>', unsafe_allow_html=True)
            score_table = pd.DataFrame({"Week": [f"Week {i}" for i in range(1, 9)], "Score": ind_scores})
            st.dataframe(score_table, hide_index=True, width="stretch", height=305)

    st.markdown('<div class="chart-title">Dataset Records</div>', unsafe_allow_html=True)
    display_cols = ["individual_id", "age", *WEEK_COLUMNS, "follow_up_outcome", "cluster_id", "cluster_name"]
    st.dataframe(filtered_df[display_cols], hide_index=True, width="stretch", height=320)


# ---------------------------------------------------------------------------
# PAGE 3: TRAJECTORY DISCOVERY
# ---------------------------------------------------------------------------
elif selected_page == "Trajectory Discovery":
    st.markdown('<div class="page-title">Trajectory Discovery (K-Means, k = 4)</div>', unsafe_allow_html=True)

    cols = st.columns(4)
    for col, (cid, info) in zip(cols, sorted(cluster_info.items())):
        w1 = info["raw_avg_trajectory"][0]
        w8 = info["raw_avg_trajectory"][-1]
        with col:
            st.markdown(
                f"""
                <div class="cluster-card" style="border-top: 4px solid {info['color']};">
                    <span class="cluster-pill" style="background:{info['color']};">Cluster {cid}</span>
                    <h4 style="margin:0.15rem 0 0.3rem 0; font-size:1.0rem; color:#0F172A;">{info['name']}</h4>
                    <div style="font-size:1.35rem; font-weight:700; color:#0F172A;">
                        {info['size']} <span style="font-size:0.85rem; font-weight:500; color:#64748B;">({info['percentage']:.1f}%)</span>
                    </div>
                    <div style="font-size:0.82rem; color:#475569; margin-top:0.4rem;">
                        Avg W1 → W8: <strong>{w1:.1f} → {w8:.1f}</strong><br>
                        Slope: <strong>{info['slope']:+.2f}/wk</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    view_mode = st.radio(
        "Display Scale",
        ["Average Raw Score (0–10)", "Mean-Centered Shape (Model Input)"],
        horizontal=True,
    )

    c_traj, c_pca = st.columns([1.05, 1.0])
    with c_traj:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Cluster Average Trajectories</div>', unsafe_allow_html=True)
            fig_clusters = go.Figure()
            for cid, info in sorted(cluster_info.items()):
                y_vals = info["raw_avg_trajectory"] if view_mode.startswith("Average Raw") else info["centroid_centered"]
                fig_clusters.add_trace(
                    go.Scatter(
                        x=WEEK_LABELS,
                        y=y_vals,
                        mode="lines+markers",
                        name=f"C{cid}: {info['short_label']}",
                        line=dict(color=info["color"], width=3.2),
                        marker=dict(size=7),
                    )
                )
            apply_clean_layout(fig_clusters, height=390, legend_bottom=True)
            if view_mode.startswith("Average Raw"):
                fig_clusters.update_yaxes(title="Distress Score (0–10)", range=[0, 10])
            else:
                fig_clusters.add_hline(y=0, line_dash="dot", line_color="#94A3B8")
                fig_clusters.update_yaxes(title="Deviation from Mean", range=[-3.5, 3.5])
            fig_clusters.update_xaxes(title="Week")
            st.plotly_chart(fig_clusters, width="stretch")

    with c_pca:
        with st.container(border=True):
            st.markdown(f'<div class="chart-title">2D PCA Projection (Silhouette = {silhouette_val:.3f})</div>', unsafe_allow_html=True)
            fig_pca = px.scatter(
                df,
                x="pca_1",
                y="pca_2",
                color="cluster_name",
                color_discrete_map=CLUSTER_COLOR_MAP,
                hover_data=["individual_id", "age", "mean_distress", "week_1", "week_8"],
                labels={
                    "pca_1": f"PC1 ({pca_var[0] * 100:.1f}% var)",
                    "pca_2": f"PC2 ({pca_var[1] * 100:.1f}% var)",
                    "cluster_name": "",
                },
            )
            fig_pca.update_traces(marker=dict(size=7, opacity=0.84, line=dict(width=0.5, color="#FFFFFF")))
            apply_clean_layout(fig_pca, height=390, legend_bottom=True)
            st.plotly_chart(fig_pca, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 4: ANALYZE INDIVIDUAL TRAJECTORY
# ---------------------------------------------------------------------------
elif selected_page == "Analyze Individual Trajectory":
    st.markdown('<div class="page-title">Analyze Individual Trajectory</div>', unsafe_allow_html=True)

    SAMPLE_PRESETS = [
        {"label": "Escalating Distress", "age": 34, "scores": [2.2, 2.8, 3.4, 4.1, 4.9, 5.8, 6.7, 7.5]},
        {"label": "Recovering (Decreasing)", "age": 42, "scores": [8.1, 7.4, 6.6, 5.8, 4.9, 4.2, 3.5, 2.8]},
        {"label": "Fluctuating Distress", "age": 29, "scores": [4.8, 7.2, 5.0, 2.6, 5.2, 7.4, 4.7, 2.9]},
        {"label": "Stable Low Distress", "age": 51, "scores": [2.1, 2.3, 1.9, 2.2, 2.0, 2.4, 2.1, 2.0]},
    ]

    if "ind_sample_idx" not in st.session_state:
        st.session_state["ind_sample_idx"] = 1
        st.session_state["ind_loaded_label"] = SAMPLE_PRESETS[0]["label"]
    if "ind_age" not in st.session_state:
        st.session_state["ind_age"] = SAMPLE_PRESETS[0]["age"]
        for i, val in enumerate(SAMPLE_PRESETS[0]["scores"], start=1):
            st.session_state[f"ind_w{i}"] = val

    def load_next_sample():
        idx = st.session_state["ind_sample_idx"] % len(SAMPLE_PRESETS)
        preset = SAMPLE_PRESETS[idx]
        st.session_state["ind_age"] = preset["age"]
        for i, val in enumerate(preset["scores"], start=1):
            st.session_state[f"ind_w{i}"] = val
        st.session_state["ind_sample_idx"] = (idx + 1) % len(SAMPLE_PRESETS)
        st.session_state["ind_loaded_label"] = preset["label"]
        st.session_state["ind_analyzed"] = True

    with st.container(border=True):
        top1, top2, top3 = st.columns([1.2, 1.0, 1.0])
        with top1:
            age_val = st.number_input("Age (18–80, display only)", min_value=18, max_value=80, step=1, key="ind_age")
        with top2:
            st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
            analyze_clicked = st.button("Analyze Trajectory", type="primary", width="stretch")
        with top3:
            st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
            st.button("Try Sample Data", on_click=load_next_sample, width="stretch")

        if st.session_state.get("ind_loaded_label"):
            st.caption(f"Current preset: **{st.session_state['ind_loaded_label']}** — adjust any week below and click **Analyze Trajectory**.")

        r1_cols = st.columns(4)
        r2_cols = st.columns(4)
        weekly_inputs = []
        for i in range(4):
            with r1_cols[i]:
                weekly_inputs.append(st.slider(f"Week {i + 1}", min_value=0.0, max_value=10.0, step=0.1, key=f"ind_w{i + 1}"))
        for i in range(4, 8):
            with r2_cols[i - 4]:
                weekly_inputs.append(st.slider(f"Week {i + 1}", min_value=0.0, max_value=10.0, step=0.1, key=f"ind_w{i + 1}"))

    if analyze_clicked:
        st.session_state["ind_analyzed"] = True

    if st.session_state.get("ind_analyzed", True):
        try:
            pred = predict_individual_trajectory(
                age=age_val,
                weekly_scores=weekly_inputs,
                scaler=scaler,
                kmeans=kmeans,
                cluster_info=cluster_info,
            )

            sorted_dists = np.sort(pred["centroid_distances"])
            margin = float(sorted_dists[1] - sorted_dists[0])
            match_strength = "Strong Match" if margin >= 1.2 else ("Moderate Match" if margin >= 0.5 else "Borderline Match")

            w_start = float(pred["weekly_scores"][0])
            w_end = float(pred["weekly_scores"][-1])

            st.markdown(
                f"""
                <div class="result-banner" style="border-left: 6px solid {pred['cluster_color']};">
                    <span class="cluster-pill" style="background:{pred['cluster_color']};">Cluster {pred['cluster_id']} • {match_strength}</span>
                    <h3 style="margin:0.15rem 0 0.25rem 0; color:#0F172A; font-size:1.3rem;">{pred['cluster_name']}</h3>
                    <p style="margin:0; color:#334155; font-size:0.93rem;">
                        Your scores move from <strong>{w_start:.1f}</strong> (Week 1) to <strong>{w_end:.1f}</strong> (Week 8)
                        with an average of <strong>{pred['individual_mean']:.2f}</strong>, aligning closest with
                        <strong>Cluster {pred['cluster_id']} ({pred['cluster_name']})</strong>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.markdown(
                    f'<div class="kpi-card" style="border-top-color:{pred["cluster_color"]};"><div class="kpi-label">Predicted Group</div><div class="kpi-value" style="font-size:1.3rem;">{pred["cluster_name"]}</div><div class="kpi-sub">Cluster ID: {pred["cluster_id"]}</div></div>',
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f'<div class="kpi-card blue"><div class="kpi-label">Start → End</div><div class="kpi-value">{w_start:.1f} → {w_end:.1f}</div><div class="kpi-sub">Net change: {pred["individual_net_change"]:+.1f} pts</div></div>',
                    unsafe_allow_html=True,
                )
            with k3:
                st.markdown(
                    f'<div class="kpi-card purple"><div class="kpi-label">8-Week Average</div><div class="kpi-value">{pred["individual_mean"]:.2f}</div><div class="kpi-sub">Slope: {pred["individual_slope"]:+.2f} / week</div></div>',
                    unsafe_allow_html=True,
                )
            with k4:
                st.markdown(
                    f'<div class="kpi-card teal"><div class="kpi-label">Individual Age</div><div class="kpi-value">{pred["age"]} yrs</div><div class="kpi-sub">Display only (not in model)</div></div>',
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

            ch1, ch2 = st.columns(2)
            with ch1:
                with st.container(border=True):
                    st.markdown('<div class="chart-title">Your Scores vs. Assigned Cluster Average</div>', unsafe_allow_html=True)
                    fig_cmp = go.Figure()
                    fig_cmp.add_trace(
                        go.Scatter(
                            x=WEEK_LABELS,
                            y=pred["weekly_scores"],
                            mode="lines+markers",
                            name="Your Trajectory",
                            line=dict(color="#1E1B4B", width=3.5),
                            marker=dict(size=8, color="#4F46E5"),
                        )
                    )
                    fig_cmp.add_trace(
                        go.Scatter(
                            x=WEEK_LABELS,
                            y=pred["cluster_avg_trajectory"],
                            mode="lines+markers",
                            name=f"Cluster {pred['cluster_id']} Avg",
                            line=dict(color=pred["cluster_color"], width=3, dash="dash"),
                            marker=dict(size=7),
                        )
                    )
                    apply_clean_layout(fig_cmp, height=340, legend_bottom=True)
                    fig_cmp.update_yaxes(title="Distress (0–10)", range=[0, 10.5])
                    fig_cmp.update_xaxes(title="Week")
                    st.plotly_chart(fig_cmp, width="stretch")

            with ch2:
                with st.container(border=True):
                    st.markdown('<div class="chart-title">Shape Alignment (Mean-Centered)</div>', unsafe_allow_html=True)
                    fig_shape = go.Figure()
                    fig_shape.add_trace(
                        go.Scatter(
                            x=WEEK_LABELS,
                            y=pred["centered_scores"],
                            mode="lines+markers",
                            name="Your Shape",
                            line=dict(color="#4F46E5", width=3),
                        )
                    )
                    fig_shape.add_trace(
                        go.Scatter(
                            x=WEEK_LABELS,
                            y=pred["cluster_centroid_centered"],
                            mode="lines+markers",
                            name="Centroid Shape",
                            line=dict(color=pred["cluster_color"], width=3, dash="dash"),
                        )
                    )
                    fig_shape.add_hline(y=0, line_dash="dot", line_color="#94A3B8")
                    apply_clean_layout(fig_shape, height=340, legend_bottom=True)
                    fig_shape.update_yaxes(title="Deviation from Mean", range=[-4.5, 4.5])
                    fig_shape.update_xaxes(title="Week")
                    st.plotly_chart(fig_shape, width="stretch")

        except ValueError as err:
            st.error(f"Invalid input: {err}")


# ---------------------------------------------------------------------------
# PAGE 5: OUTCOME ANALYSIS
# ---------------------------------------------------------------------------
elif selected_page == "Outcome Analysis":
    st.markdown('<div class="page-title">Simulated Follow-Up Outcome Analysis</div>', unsafe_allow_html=True)
    st.info("Follow-up outcomes (0–100) are synthetic, excluded from K-Means training, and evaluated strictly post-clustering.")

    o1, o2, o3 = st.columns(3)
    with o1:
        st.markdown(
            f'<div class="kpi-card purple"><div class="kpi-label">Highest Avg Outcome</div><div class="kpi-value">{outcome_res["highest_mean"]:.1f}</div><div class="kpi-sub">{outcome_res["highest_group"]}</div></div>',
            unsafe_allow_html=True,
        )
    with o2:
        st.markdown(
            f'<div class="kpi-card teal"><div class="kpi-label">Lowest Avg Outcome</div><div class="kpi-value">{outcome_res["lowest_mean"]:.1f}</div><div class="kpi-sub">{outcome_res["lowest_group"]}</div></div>',
            unsafe_allow_html=True,
        )
    with o3:
        st.markdown(
            f'<div class="kpi-card blue"><div class="kpi-label">Outcome Separation</div><div class="kpi-value">{outcome_res["outcome_spread"]:.1f} pts</div><div class="kpi-sub">Variance explained (η² = {outcome_res["eta_squared"]:.3f})</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    summary_df = outcome_res["summary_df"]
    c_bar, c_tbl = st.columns([1.05, 1.05])
    with c_bar:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Average Simulated Outcome by Cluster</div>', unsafe_allow_html=True)
            fig_out = px.bar(
                summary_df,
                x="Trajectory Pattern",
                y="Avg Follow-Up Outcome",
                error_y="Std Dev",
                color="Trajectory Pattern",
                color_discrete_map=CLUSTER_COLOR_MAP,
                text="Avg Follow-Up Outcome",
            )
            fig_out.update_traces(
                texttemplate="%{text:.1f}",
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#FFFFFF", size=14),
            )
            apply_clean_layout(fig_out, height=370, legend_bottom=False)
            fig_out.update_layout(showlegend=False)
            fig_out.update_yaxes(title="Simulated Outcome (0–100)", range=[0, 100])
            fig_out.update_xaxes(title="", tickangle=-12)
            st.plotly_chart(fig_out, width="stretch")

    with c_tbl:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Cluster Outcome Summary</div>', unsafe_allow_html=True)
            st.dataframe(summary_df, hide_index=True, width="stretch", height=230)
            st.markdown(
                f"<p style='margin:0.6rem 0 0 0; color:#334155; font-size:0.90rem;'><strong>Takeaway:</strong> "
                f"<em>{outcome_res['highest_group']}</em> averages {outcome_res['highest_mean']:.1f} vs. "
                f"<em>{outcome_res['lowest_group']}</em> at {outcome_res['lowest_mean']:.1f}—a "
                f"<strong>{outcome_res['outcome_spread']:.1f}-point separation</strong> without using outcomes in training.</p>",
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# PAGE 6: EARLIEST SEPARABLE TIMEPOINT
# ---------------------------------------------------------------------------
elif selected_page == "Earliest Separable Timepoint":
    st.markdown('<div class="page-title">Earliest Separable Timepoint</div>', unsafe_allow_html=True)

    ear_df = earliest_res["results_df"]
    thresh = earliest_res["threshold"]
    earliest_wk = earliest_res["earliest_week"]
    max_sil = float(ear_df["silhouette_score"].max())
    best_wk = int(ear_df.loc[ear_df["silhouette_score"].idxmax(), "weeks_included"])
    wk8_sil = float(ear_df.loc[ear_df["weeks_included"] == 8, "silhouette_score"].iloc[0])

    e1, e2, e3 = st.columns(3)
    with e1:
        st.markdown(
            f'<div class="kpi-card purple"><div class="kpi-label">Earliest ≥ {thresh:.2f}</div><div class="kpi-value">{"Week " + str(earliest_wk) if earliest_wk else "None"}</div><div class="kpi-sub">First crossing of threshold</div></div>',
            unsafe_allow_html=True,
        )
    with e2:
        st.markdown(
            f'<div class="kpi-card blue"><div class="kpi-label">Peak Silhouette</div><div class="kpi-value">{max_sil:.3f}</div><div class="kpi-sub">Reached at Week {best_wk}</div></div>',
            unsafe_allow_html=True,
        )
    with e3:
        st.markdown(
            f'<div class="kpi-card teal"><div class="kpi-label">Full 8-Week Score</div><div class="kpi-value">{wk8_sil:.3f}</div><div class="kpi-sub">All 8 weeks included</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    c_ear_chart, c_ear_tbl = st.columns([1.2, 1.0])
    with c_ear_chart:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Silhouette Score Across Progressive Time Windows</div>', unsafe_allow_html=True)
            fig_ear = go.Figure()
            fig_ear.add_trace(
                go.Scatter(
                    x=ear_df["weeks_included"],
                    y=ear_df["silhouette_score"],
                    mode="lines+markers",
                    name="Silhouette Score",
                    line=dict(color="#4F46E5", width=3.5),
                    marker=dict(size=9),
                )
            )
            fig_ear.add_hline(
                y=thresh,
                line_dash="dash",
                line_color="#10B981",
                annotation_text=f"Threshold ({thresh:.2f})",
                annotation_position="bottom left",
            )
            if earliest_wk is not None:
                ear_val = float(ear_df.loc[ear_df["weeks_included"] == earliest_wk, "silhouette_score"].iloc[0])
                fig_ear.add_trace(
                    go.Scatter(
                        x=[earliest_wk],
                        y=[ear_val],
                        mode="markers",
                        name=f"Earliest Crossing (Week {earliest_wk}: {ear_val:.3f})",
                        marker=dict(size=14, color="#EF4444", symbol="star"),
                    )
                )
            apply_clean_layout(fig_ear, height=370, legend_bottom=True)
            fig_ear.update_xaxes(title="Weeks Included", dtick=1)
            fig_ear.update_yaxes(title="Silhouette Score", range=[0.2, 0.72])
            st.plotly_chart(fig_ear, width="stretch")

    with c_ear_tbl:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Week-by-Week Results</div>', unsafe_allow_html=True)
            st.dataframe(ear_df, hide_index=True, width="stretch", height=255)
            st.markdown(
                f"<p style='margin:0.6rem 0 0 0; color:#334155; font-size:0.89rem;'><strong>Interpretation:</strong> "
                f"Week 2 crosses {thresh:.2f} (1D centered difference), dips at Weeks 3–5 as multi-week fluctuations emerge, "
                f"and rises steadily to <strong>0.543</strong> by Week 6 and <strong>{wk8_sil:.3f}</strong> by Week 8.</p>",
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# PAGE 7: BASELINE COMPARISON
# ---------------------------------------------------------------------------
elif selected_page == "Baseline Comparison":
    st.markdown('<div class="page-title">Trajectory Clustering vs. Week-8 Quantile Baseline</div>', unsafe_allow_html=True)

    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown(
            '<div class="kpi-card blue"><div class="kpi-label">Baseline Method</div><div class="kpi-value">3 Quantiles</div><div class="kpi-sub">Week-8 score only (Low / Med / High)</div></div>',
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            f'<div class="kpi-card purple"><div class="kpi-label">Baseline Outcome η²</div><div class="kpi-value">{baseline_res["baseline_eta_squared"]:.3f}</div><div class="kpi-sub">Variance explained by Week 8</div></div>',
            unsafe_allow_html=True,
        )
    with b3:
        st.markdown(
            f'<div class="kpi-card teal"><div class="kpi-label">Trajectory Outcome η²</div><div class="kpi-value">{baseline_res["trajectory_eta_squared"]:.3f}</div><div class="kpi-sub">Variance explained by trajectory</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    c_heat, c_outcmp = st.columns(2)
    with c_heat:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Week-8 Quantiles vs. Trajectory Clusters</div>', unsafe_allow_html=True)
            ct = baseline_res["crosstab"].copy()
            short_cols = [c.replace(" Distress", "") for c in ct.columns]
            fig_heat = px.imshow(
                ct.values,
                x=short_cols,
                y=ct.index.tolist(),
                text_auto=True,
                color_continuous_scale="Blues",
                aspect="auto",
                labels=dict(x="Trajectory Cluster", y="Week-8 Group", color="Count"),
            )
            apply_clean_layout(fig_heat, height=350, legend_bottom=False)
            fig_heat.update_xaxes(tickangle=0)
            st.plotly_chart(fig_heat, width="stretch")

    with c_outcmp:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Follow-Up Outcomes by Week-8 Quantile</div>', unsafe_allow_html=True)
            base_out = baseline_res["baseline_outcomes"]
            fig_bo = px.bar(
                base_out,
                x="Baseline Group",
                y="Avg Follow-Up Outcome",
                error_y="Std Dev",
                color="Baseline Group",
                color_discrete_map={
                    "Low Distress": "#10B981",
                    "Medium Distress": "#F59E0B",
                    "High Distress": "#EF4444",
                },
                text="Avg Follow-Up Outcome",
            )
            fig_bo.update_traces(
                texttemplate="%{text:.1f}",
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#FFFFFF", size=14),
            )
            apply_clean_layout(fig_bo, height=350, legend_bottom=False)
            fig_bo.update_layout(showlegend=False)
            fig_bo.update_yaxes(title="Simulated Outcome (0–100)", range=[0, 100])
            fig_bo.update_xaxes(title="")
            st.plotly_chart(fig_bo, width="stretch")

    col_ex_chart, col_ex_text = st.columns([1.25, 1.0])
    with col_ex_chart:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Same Week-8 Score, Different Histories</div>', unsafe_allow_html=True)
            fig_ex = go.Figure()
            for _, row in baseline_res["examples_df"].iterrows():
                cname = row["cluster_name"]
                short_c = cname.replace(" Distress", "")
                fig_ex.add_trace(
                    go.Scatter(
                        x=WEEK_LABELS,
                        y=[float(row[c]) for c in WEEK_COLUMNS],
                        mode="lines+markers",
                        name=f"{row['individual_id']} ({short_c}, W8={row['week_8']:.1f})",
                        line=dict(color=CLUSTER_COLOR_MAP.get(cname, "#4F46E5"), width=3),
                        marker=dict(size=7),
                    )
                )
            apply_clean_layout(fig_ex, height=330, legend_bottom=True)
            fig_ex.update_yaxes(title="Distress (0–10)", range=[0, 10])
            fig_ex.update_xaxes(title="Week")
            st.plotly_chart(fig_ex, width="stretch")

    with col_ex_text:
        st.markdown(
            """
            <div class="section-card" style="height: 100%;">
                <h4>Why Trajectory Shape Matters</h4>
                <p>All three individuals on the left end Week 8 around <strong>4.9–5.2</strong>—so a baseline snapshot treats them identically.</p>
                <ul style="margin-bottom:0; padding-left:1.1rem;">
                    <li><strong>Decreasing:</strong> Recovering downward from ~8.0.</li>
                    <li><strong>Increasing:</strong> Escalating upward from ~2.0.</li>
                    <li><strong>Fluctuating:</strong> Repeated spikes and drops.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# PAGE 8: ABOUT THE PROJECT
# ---------------------------------------------------------------------------
elif selected_page == "About the Project":
    st.markdown('<div class="page-title">About the Project</div>', unsafe_allow_html=True)

    concepts = [
        ("What is Unsupervised Learning?", "Finds natural groupings in unlabeled data without using target outcomes during training."),
        ("What is K-Means Clustering?", "Partitions individuals into k = 4 groups by assigning each trajectory to its nearest centroid."),
        ("Why Use K-Means Here?", "It is fast, reproducible, and produces clear average trajectory centroids for every group."),
        ("What is Trajectory Analysis?", "Studies how distress changes across 8 weeks by centering each curve around its own average."),
        ("What is PCA?", "Compresses 8 weekly features into 2 axes (PC1, PC2) so clusters can be plotted on a 2D chart."),
        ("What is a Silhouette Score?", "Measures how well-separated clusters are (-1 to +1); higher values mean tighter, distinct groups."),
        ("Why Compare Against a Baseline?", "Proves that 8-week trajectory shapes separate outcomes better than looking at Week 8 alone."),
    ]

    for i in range(0, len(concepts), 2):
        row_cols = st.columns(2)
        for j, col in enumerate(row_cols):
            if i + j < len(concepts):
                title, body = concepts[i + j]
                with col:
                    st.markdown(
                        f'<div class="section-card"><h4>{title}</h4><p style="margin-bottom:0;">{body}</p></div>',
                        unsafe_allow_html=True,
                    )

render_disclaimer()
