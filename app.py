# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =========================
# App Config
# =========================
st.set_page_config(page_title="Wholesale Customer Segmentation", layout="wide")
st.title("📦 Wholesale Customer Segmentation Dashboard")

# =========================
# Data Load
# =========================
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("🔍 Dataset Preview")
    st.dataframe(df.head())

    # =========================
    # Task 1 & 2: Feature Selection
    # =========================
    st.subheader("📊 Feature Selection")
    features = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
    X = df[features].values

    st.write(
        "Selected features represent **direct spending behavior**, "
        "which is essential for customer segmentation."
    )

    # =========================
    # Task 3: Data Preparation
    # =========================
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # =========================
    # Task 4 & 5: Elbow Method
    # =========================
    st.subheader("📈 Elbow Method for Optimal K")
    wcss = []
    K_range = range(1, 11)
    for i in K_range:
        kmeans = KMeans(n_clusters=i, init="k-means++", random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)

    fig1, ax1 = plt.subplots()
    ax1.plot(K_range, wcss, marker="o")
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("WCSS")
    ax1.set_title("Elbow Method")
    st.pyplot(fig1)

    # =========================
    # Task 6: Cluster Assignment
    # =========================
    st.sidebar.header("Model Settings")
    k = st.sidebar.slider("Select number of clusters (K)", 2, 6, 3)

    kmeans = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    df["Cluster"] = clusters

    st.subheader("🧩 Clustered Dataset")
    st.dataframe(df.head())

    # =========================
    # Task 7: Cluster Visualization
    # =========================
    st.subheader("🎯 Cluster Visualization")

    fig2, ax2 = plt.subplots()
    for i in range(k):
        ax2.scatter(
            X_scaled[clusters == i, 2],
            X_scaled[clusters == i, 4],
            s=80,
            label=f"Cluster {i}",
        )

    ax2.scatter(
        kmeans.cluster_centers_[:, 2],
        kmeans.cluster_centers_[:, 4],
        s=250,
        label="Centroids",
        marker="X",
    )

    ax2.set_xlabel("Grocery Spending (scaled)")
    ax2.set_ylabel("Detergents & Paper Spending (scaled)")
    ax2.set_title("Customer Segments")
    ax2.legend()
    st.pyplot(fig2)

    # =========================
    # Task 8: Cluster Profiling
    # =========================
    st.subheader("📌 Cluster Profiling")
    cluster_profile = df.groupby("Cluster")[features].mean()
    st.dataframe(cluster_profile)

    # =========================
    # Task 9: Business Insights
    # =========================
    st.subheader("💡 Business Insights")
    for i in range(k):
        st.markdown(
            f"""
            **Cluster {i}**
            - Focus inventory on dominant spending categories  
            - Apply targeted promotions for top products  
            - Upsell complementary items based on buying pattern
            """
        )

    # =========================
    # Task 10: Stability & Limitation
    # =========================
    st.subheader("⚠️ Stability & Limitations")
    kmeans_alt = KMeans(n_clusters=k, init="k-means++", random_state=99, n_init=10)
    clusters_alt = kmeans_alt.fit_predict(X_scaled)

    stability = np.mean(clusters == clusters_alt)
    st.write(f"Cluster Stability Score: **{stability:.2f}**")

    st.write(
        "**Limitation:** K-Means assumes spherical clusters and is sensitive to outliers "
        "and feature scaling."
    )

else:
    st.info("⬅️ Upload a CSV file to begin clustering.")