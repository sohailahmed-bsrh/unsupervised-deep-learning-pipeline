import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Unsupervised ML & Segmentation Pipeline | Sohail Ahmed",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Custom CSS & Typography
# ---------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

[data-testid="stAppViewContainer"] {
    background-color: #F8FAFC;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}

.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #2563EB 100%);
    padding: 2rem 2.25rem;
    border-radius: 16px;
    color: #FFFFFF;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.18);
}

.hero-badge {
    display: inline-block;
    background: rgba(56, 189, 248, 0.16);
    color: #7DD3FC;
    border: 1px solid rgba(125, 211, 252, 0.35);
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.75rem;
}

.hero-title {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin: 0 0 0.4rem 0;
    color: #FFFFFF;
    line-height: 1.2;
}

.hero-subtitle {
    font-size: 0.98rem;
    color: #CBD5E1;
    margin: 0;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}

.kpi-label {
    font-size: 0.76rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.35rem;
}

.kpi-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.15;
}

.kpi-sub {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 0.25rem;
}

.sidebar-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.75rem;
    font-size: 0.86rem;
    color: #334155;
}

.app-footer {
    text-align: center;
    color: #64748B;
    font-size: 0.85rem;
    padding: 1.5rem 0 0.5rem 0;
    border-top: 1px solid #E2E8F0;
    margin-top: 2.5rem;
}
</style>
""",
    unsafe_allow_html=True,
)


def render_kpi(label: str, value: str, sub: str = "") -> None:
    sub_html = f"<div class='kpi-sub'>{sub}</div>" if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family="Inter, sans-serif", color="#0F172A", size=12),
        title_font=dict(size=15, color="#0F172A"),
        margin=dict(l=20, r=20, t=50, b=30),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
    )
    return fig


# ---------------------------------------------------------
# Data Loading & Caching
# ---------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    mall_paths = [
        os.path.join(os.path.dirname(__file__), "data", "Mall_Customers.csv"),
        os.path.join(os.path.dirname(__file__), "Mall_Customers.csv"),
    ]
    for path in mall_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df.columns = [
                c.replace("(k$)", "k$").replace(" (1-100)", "") for c in df.columns
            ]
            return df

    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame(
        {
            "CustomerID": range(1, n + 1),
            "Gender": rng.choice(["Male", "Female"], n),
            "Age": rng.integers(18, 70, n),
            "Annual Income k$": rng.integers(15, 140, n),
            "Spending Score": rng.integers(1, 100, n),
        }
    )


df_raw = load_data()

# ---------------------------------------------------------
# Sidebar Navigation & Clustering Controls
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### Unsupervised Pipeline")
    st.markdown(
        """
        <div class="sidebar-card">
            <strong>Portfolio Project</strong><br>
            Engineered by <strong>Sohail Ahmed</strong><br>
            <a href="https://sohail.devsil.com" target="_blank" style="color:#2563EB;text-decoration:none;">sohail.devsil.com</a>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### Clustering Controls")
    k_clusters = st.slider("Number of Clusters (K)", min_value=2, max_value=8, value=5)
    all_genders = sorted(df_raw["Gender"].dropna().unique().tolist())
    selected_gender = st.multiselect("Gender Filter", all_genders, default=all_genders)

filtered_df = df_raw[df_raw["Gender"].isin(selected_gender)].copy()
if filtered_df.empty:
    st.warning("No records match the gender filter. Showing full dataset.")
    filtered_df = df_raw.copy()

feat_cols = ["Annual Income k$", "Spending Score"]
X = filtered_df[feat_cols]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
filtered_df["Cluster"] = kmeans.fit_predict(X_scaled)
filtered_df["Cluster_Label"] = filtered_df["Cluster"].apply(lambda x: f"Segment {x + 1}")
sil_score = float(silhouette_score(X_scaled, filtered_df["Cluster"]))

# PCA 2D Projection across Age, Income, Spending
pca_features = StandardScaler().fit_transform(
    filtered_df[["Age", "Annual Income k$", "Spending Score"]]
)
pca = PCA(n_components=2, random_state=42)
pca_coords = pca.fit_transform(pca_features)
filtered_df["PCA_1"] = pca_coords[:, 0]
filtered_df["PCA_2"] = pca_coords[:, 1]
pca_var = pca.explained_variance_ratio_.sum() * 100

# ---------------------------------------------------------
# Hero Header & KPIs
# ---------------------------------------------------------
st.markdown(
    """
<div class="hero-banner">
    <div class="hero-badge">Unsupervised ML &bull; Latent Space Segmentation</div>
    <h1 class="hero-title">Unsupervised Customer Segmentation &amp; PCA Pipeline</h1>
    <p class="hero-subtitle">
        K-Means behavioral clustering, Silhouette &amp; Elbow optimization, and Principal Component Analysis (PCA) projection.
    </p>
</div>
""",
    unsafe_allow_html=True,
)

total_customers = len(filtered_df)
avg_income = float(filtered_df["Annual Income k$"].mean())
avg_spend = float(filtered_df["Spending Score"].mean())

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi("Analyzed Customers", f"{total_customers:,}", "Filtered cohort size")
with k2:
    render_kpi("Active Clusters (K)", str(k_clusters), f"Silhouette: {sil_score:.3f}")
with k3:
    render_kpi("Avg Annual Income", f"${avg_income:.1f}k", f"Avg Spending: {avg_spend:.1f}/100")
with k4:
    render_kpi("PCA Variance Retained", f"{pca_var:.1f}%", "2-component projection")

st.write("")

# ---------------------------------------------------------
# Tabs Structure
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Cluster & PCA Visualizer",
        "Segment Classifier",
        "Elbow & Silhouette",
        "Data & Methodology",
    ]
)

with tab1:
    centroids = scaler.inverse_transform(kmeans.cluster_centers_)
    centroid_df = pd.DataFrame(centroids, columns=feat_cols)
    centroid_df["Cluster_Label"] = [f"C{i + 1}" for i in range(k_clusters)]

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        fig_cluster = px.scatter(
            filtered_df,
            x="Annual Income k$",
            y="Spending Score",
            color="Cluster_Label",
            size="Age",
            hover_data=["CustomerID", "Gender", "Age"],
            title=f"K-Means Customer Segmentation (K={k_clusters})",
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        fig_cluster.add_trace(
            go.Scatter(
                x=centroid_df["Annual Income k$"],
                y=centroid_df["Spending Score"],
                mode="markers+text",
                marker=dict(
                    symbol="x", size=13, color="#0F172A", line=dict(width=2, color="#FFFFFF")
                ),
                text=centroid_df["Cluster_Label"],
                textposition="top center",
                name="Centroids",
            )
        )
        st.plotly_chart(style_fig(fig_cluster, 440), use_container_width=True)

    with c2:
        fig_pca = px.scatter(
            filtered_df,
            x="PCA_1",
            y="PCA_2",
            color="Cluster_Label",
            hover_data=["Age", "Annual Income k$", "Spending Score"],
            title=f"2D PCA Projection ({pca_var:.1f}% Variance)",
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        st.plotly_chart(style_fig(fig_pca, 440), use_container_width=True)

    summary_table = (
        filtered_df.groupby("Cluster_Label")
        .agg(
            Size=("CustomerID", "count"),
            Avg_Income=("Annual Income k$", "mean"),
            Avg_Spending=("Spending Score", "mean"),
            Avg_Age=("Age", "mean"),
        )
        .reset_index()
    )
    summary_table["% of Total"] = (summary_table["Size"] / len(filtered_df)) * 100
    st.dataframe(
        summary_table.style.format(
            {
                "Avg_Income": "${:.1f}k",
                "Avg_Spending": "{:.1f}/100",
                "Avg_Age": "{:.1f} yrs",
                "% of Total": "{:.1f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

with tab2:
    st.markdown(
        "Map a prospective customer profile to the nearest K-Means behavioral segment."
    )
    col_i1, col_i2, col_i3 = st.columns(3)
    with col_i1:
        in_income = st.slider("Annual Income ($k)", 15, 140, 75)
    with col_i2:
        in_spend = st.slider("Spending Score (1-100)", 1, 100, 50)
    with col_i3:
        in_age = st.slider("Customer Age", 18, 70, 32)

    if st.button("Assign Behavioral Segment", type="primary"):
        input_df = pd.DataFrame([[in_income, in_spend]], columns=feat_cols)
        scaled_input = scaler.transform(input_df)
        pred_cluster = int(kmeans.predict(scaled_input)[0])

        st.success(f"**Assigned Cluster:** `Segment {pred_cluster + 1}` (Age {in_age})")

        if in_income > 70 and in_spend > 60:
            st.markdown(
                "**Persona: High-Value VIP** — High earnings and high spending velocity. Target with exclusive drops and concierge loyalty perks."
            )
        elif in_income > 70 and in_spend < 40:
            st.markdown(
                "**Persona: Affluent Conservative** — High income with selective spending. Target with quality-first, value-oriented messaging."
            )
        elif in_income < 40 and in_spend > 60:
            st.markdown(
                "**Persona: Aspirational Spender** — Moderate income with high engagement. Target with flexible payment plans and social promos."
            )
        else:
            st.markdown(
                "**Persona: Balanced Mainstream** — Steady income-to-spend ratio. Target with seasonal bundles and loyalty points."
            )

with tab3:
    inertias = []
    silhouettes = []
    k_range = list(range(2, 9))
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, km.labels_))

    c_opt1, c_opt2 = st.columns(2, gap="large")
    with c_opt1:
        fig_elbow = px.line(
            x=k_range,
            y=inertias,
            markers=True,
            title="Elbow Method (Within-Cluster Sum of Squares)",
            labels={"x": "Number of Clusters (K)", "y": "Inertia (WCSS)"},
        )
        fig_elbow.update_traces(line_color="#2563EB", line_width=3)
        st.plotly_chart(style_fig(fig_elbow, 380), use_container_width=True)

    with c_opt2:
        fig_sil = px.line(
            x=k_range,
            y=silhouettes,
            markers=True,
            title="Silhouette Score Across K Values",
            labels={"x": "Number of Clusters (K)", "y": "Silhouette Score"},
        )
        fig_sil.update_traces(line_color="#10B981", line_width=3)
        st.plotly_chart(style_fig(fig_sil, 380), use_container_width=True)

with tab4:
    st.markdown(
        """
        ### Unsupervised Pipeline Architecture
        - **Feature Scaling:** `StandardScaler` normalizes Income and Spending Score so Euclidean distance is scale-invariant.
        - **Clustering:** K-Means (`n_init=10`) partitions customers into behavioral segments, validated via Inertia Elbow and Silhouette Score.
        - **Dimensionality Reduction:** 2-component PCA projects Age, Income, and Spending Score into a 2D latent view.
        """
    )
    st.download_button(
        "Download Segmented Customers (CSV)",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="segmented_customers.csv",
        mime="text/csv",
        use_container_width=True,
    )

st.markdown(
    """
<div class="app-footer">
    <strong>Unsupervised Customer Segmentation &amp; PCA Pipeline</strong> &bull; Engineered by <strong>Sohail Ahmed</strong> &bull;
    <a href="https://sohail.devsil.com" target="_blank" style="color:#2563EB;text-decoration:none;">sohail.devsil.com</a>
</div>
""",
    unsafe_allow_html=True,
)
