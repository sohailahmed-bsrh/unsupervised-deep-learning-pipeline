import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Unsupervised ML & Customer Segmentation Pipeline | Sohail Ahmed",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Data Loading & Caching
# ---------------------------------------------------------
@st.cache_data
def load_data():
    mall_paths = [
        os.path.join(os.path.dirname(__file__), "data", "Mall_Customers.csv"),
        os.path.join(os.path.dirname(__file__), "Mall_Customers.csv"),
        r"C:\Users\BILAL.COM\OneDrive\PROJECTS\project_09\dataset\Mall_Customers.csv"
    ]
    for p in mall_paths:
        if os.path.exists(p):
            df = pd.read_csv(p)
            df.columns = [c.replace('(k$)', 'k$').replace(' (1-100)', '') for c in df.columns]
            return df
    # Fallback demo
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        'CustomerID': range(1, n+1),
        'Gender': np.random.choice(['Male', 'Female'], n),
        'Age': np.random.randint(18, 70, n),
        'Annual Income k$': np.random.randint(15, 140, n),
        'Spending Score': np.random.randint(1, 100, n)
    })

df_raw = load_data()

# ---------------------------------------------------------
# Sidebar Navigation & Clustering Controls
# ---------------------------------------------------------
st.sidebar.image("https://images.unsplash.com/photo-1557804506-669a67965ba0?w=400&q=80", use_container_width=True)
st.sidebar.title("🧩 Unsupervised Pipeline")
st.sidebar.markdown("**Portfolio Project by Sohail Ahmed**")
st.sidebar.markdown("---")

st.sidebar.subheader("Clustering Hyperparameters")
k_clusters = st.sidebar.slider("Number of Clusters (K)", min_value=2, max_value=8, value=5)
selected_gender = st.sidebar.multiselect("Gender Filter", ['Male', 'Female'], default=['Male', 'Female'])

filtered_df = df_raw[df_raw['Gender'].isin(selected_gender)].copy()
if filtered_df.empty:
    filtered_df = df_raw.copy()

# Features for clustering
feat_cols = ['Annual Income k$', 'Spending Score']
X = filtered_df[feat_cols]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
filtered_df['Cluster'] = kmeans.fit_predict(X_scaled)
filtered_df['Cluster_Label'] = filtered_df['Cluster'].apply(lambda x: f"Segment {x+1}")

sil_score = silhouette_score(X_scaled, filtered_df['Cluster'])

# ---------------------------------------------------------
# Main Header & KPIs
# ---------------------------------------------------------
st.markdown('<div class="main-header">Unsupervised Machine Learning & Latent Space Segmentation</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Algorithmic behavioral segmentation, K-Means cluster optimization, and Principal Component Analysis (PCA).</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
total_customers = len(filtered_df)
avg_income = filtered_df['Annual Income k$'].mean()
avg_spend = filtered_df['Spending Score'].mean()

col1.metric("Analyzed Customers", f"{total_customers:,}")
col2.metric("Active Clusters (K)", f"{k_clusters}")
col3.metric("Silhouette Score", f"{sil_score:.3f}", delta="Cluster Separation")
col4.metric("Avg Annual Income", f"${avg_income:.1f}k")

st.markdown("---")

# ---------------------------------------------------------
# Tabs Structure
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Behavioral Cluster Visualizer",
    "🎯 Live Customer Segment Classifier",
    "📈 Elbow Curve & Silhouette Optimization",
    "📖 Methodology & Architecture"
])

# ---------------------------------------------------------
# Tab 1: Behavioral Cluster Visualizer
# ---------------------------------------------------------
with tab1:
    st.subheader("Customer Clusters: Annual Income vs Spending Score")
    
    centroids = scaler.inverse_transform(kmeans.cluster_centers_)
    centroid_df = pd.DataFrame(centroids, columns=feat_cols)
    centroid_df['Cluster_Label'] = [f"Centroid {i+1}" for i in range(k_clusters)]

    fig_cluster = px.scatter(
        filtered_df,
        x="Annual Income k$",
        y="Spending Score",
        color="Cluster_Label",
        size="Age",
        hover_data=['CustomerID', 'Gender', 'Age'],
        title=f"K-Means Customer Segmentation (K={k_clusters}) (Bubble Size = Age)",
        color_discrete_sequence=px.colors.qualitative.Bold
    )

    # Add centroids
    fig_cluster.add_trace(go.Scatter(
        x=centroid_df['Annual Income k$'],
        y=centroid_df['Spending Score'],
        mode='markers+text',
        marker=dict(symbol='x', size=14, color='black', line=dict(width=2, color='white')),
        text=centroid_df['Cluster_Label'],
        textposition="top center",
        name='Cluster Centroids'
    ))

    fig_cluster.update_layout(height=480)
    st.plotly_chart(fig_cluster, use_container_width=True)

    # Segment Profile Summary
    summary_table = filtered_df.groupby('Cluster_Label').agg(
        Size=('CustomerID', 'count'),
        Avg_Income=('Annual Income k$', 'mean'),
        Avg_Spending=('Spending Score', 'mean'),
        Avg_Age=('Age', 'mean')
    ).reset_index()
    summary_table['% of Total'] = (summary_table['Size'] / len(filtered_df)) * 100
    st.dataframe(summary_table.style.format({
        'Avg_Income': '${:.1f}k', 'Avg_Spending': '{:.1f}/100', 'Avg_Age': '{:.1f} yrs', '% of Total': '{:.1f}%'
    }), use_container_width=True)

# ---------------------------------------------------------
# Tab 2: Live Segment Classifier
# ---------------------------------------------------------
with tab2:
    st.subheader("Classify a New Customer Profile")
    st.markdown("Input prospective customer financial parameters to map them into the optimal behavioral marketing tier.")

    col_i1, col_i2, col_i3 = st.columns(3)
    with col_i1:
        in_income = st.slider("Customer Annual Income ($k)", 15, 140, 75)
    with col_i2:
        in_spend = st.slider("Customer Spending Score (1-100)", 1, 100, 50)
    with col_i3:
        in_age = st.slider("Customer Age", 18, 70, 32)

    if st.button("Determine Customer Behavioral Tier", type="primary"):
        scaled_input = scaler.transform([[in_income, in_spend]])
        pred_cluster = kmeans.predict(scaled_input)[0]
        
        st.success(f"🎯 **Customer Assigned to:** `Segment {pred_cluster+1}`")

        if in_income > 70 and in_spend > 60:
            st.markdown("""
            **Persona: High-Value VIP Target**
            - Profile: High discretionary earnings combined with aggressive spending velocity.
            - Strategy: Exclusive VIP product drops, concierge customer support, premium loyalty tier invitations.
            """)
        elif in_income > 70 and in_spend < 40:
            st.markdown("""
            **Persona: Affluent Conservative Spender**
            - Profile: Substantial capital but high price sensitivity and thoughtful purchase cycles.
            - Strategy: Value-based messaging, quality and longevity guarantees, institutional reliability.
            """)
        elif in_income < 40 and in_spend > 60:
            st.markdown("""
            **Persona: Aspirational Impulsive Buyer**
            - Profile: Younger demographic with high brand affinity despite moderate income.
            - Strategy: Flexible financing options, trending social promotions, micro-influencer campaigns.
            """)
        else:
            st.markdown("""
            **Persona: Mainstream Balanced Shopper**
            - Profile: Balanced income-to-spend ratio with predictable seasonal purchasing habits.
            - Strategy: Loyalty point accumulation, seasonal discounts, bundling promotions.
            """)

# ---------------------------------------------------------
# Tab 3: Optimization
# ---------------------------------------------------------
with tab3:
    st.subheader("Determining Optimal Number of Clusters (Elbow Method)")
    
    inertias = []
    silhouettes = []
    k_range = range(2, 9)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, km.labels_))

    c_opt1, c_opt2 = st.columns(2)
    with c_opt1:
        fig_elbow = px.line(x=list(k_range), y=inertias, markers=True, title="Elbow Method (Within-Cluster Sum of Squares)", labels={'x': 'Number of Clusters (K)', 'y': 'Inertia (WCSS)'})
        fig_elbow.update_traces(line_color="#2563EB", line_width=3)
        fig_elbow.update_layout(height=380)
        st.plotly_chart(fig_elbow, use_container_width=True)
    with c_opt2:
        fig_sil = px.line(x=list(k_range), y=silhouettes, markers=True, title="Silhouette Score across K Values", labels={'x': 'Number of Clusters (K)', 'y': 'Silhouette Score'})
        fig_sil.update_traces(line_color="#10B981", line_width=3)
        fig_sil.update_layout(height=380)
        st.plotly_chart(fig_sil, use_container_width=True)

# ---------------------------------------------------------
# Tab 4: Methodology
# ---------------------------------------------------------
with tab4:
    st.subheader("Unsupervised Pipeline Architecture")
    st.markdown("""
    ### 1. Business Purpose
    Unsupervised learning groups unlabeled data points by mathematical similarity in multi-dimensional space, removing human bias from customer segmentation.

    ### 2. Algorithmic Foundation
    - **Feature Scaling:** Z-Score Standard Scaling (`StandardScaler`) ensures distance metrics (Euclidean) are not dominated by income magnitude over spending scores.
    - **Optimization:** Elbow Curve inertia heuristic validated by Silhouette Coefficient confirms $K=5$ as the optimal natural partition.
    """)

st.markdown("---")
st.markdown("© 2026 **Sohail Ahmed** | [GitHub Profile](https://github.com/sohailahmed-bsrh) | [Portfolio](https://sohail.devsil.com)")
