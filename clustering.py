# clustering.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt
import seaborn as sns

def run_clustering(df_cleaned):
    # Prepare data for clustering (use numerical columns only)
    numerical_df = df_cleaned.select_dtypes(include=['float64', 'int64'])

    # Normalize/Scale the data
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(numerical_df)

    st.title("Clustering Analysis")

    # 1. K-Means Clustering

    st.write("### K-Means Clustering")

    # Elbow Method to determine optimal number of clusters (K)
    st.write("#### Elbow Method to determine optimal K")
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=42)
        kmeans.fit(scaled_data)
        wcss.append(kmeans.inertia_)

    # Plot the Elbow graph
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, 11), wcss)
    plt.title('Elbow Method for Optimal K')
    plt.xlabel('Number of Clusters')
    plt.ylabel('WCSS (Within-Cluster Sum of Squares)')
    st.pyplot(plt)

    # Ask the user to input the optimal number of clusters (K)
    k_optimal = st.number_input("Enter the Optimal Number of Clusters (K)", min_value=1, max_value=10, value=3)

    # Apply K-Means with the selected K
    kmeans = KMeans(n_clusters=k_optimal, init='k-means++', max_iter=300, n_init=10, random_state=42)
    kmeans.fit(scaled_data)

    # Add the cluster labels to the original dataframe
    df_cleaned['kmeans_cluster'] = kmeans.labels_

    # Visualize the clusters using PCA for dimensionality reduction (2D plot)
    pca = PCA(n_components=2)
    pca_components = pca.fit_transform(scaled_data)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=pca_components[:, 0], y=pca_components[:, 1], hue=df_cleaned['kmeans_cluster'], palette='Set1', s=100, alpha=0.7)
    plt.title('K-Means Clustering (2D PCA Visualization)')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    st.pyplot(plt)

    # Display the cluster centers
    st.write("### K-Means Cluster Centers:")
    st.write(kmeans.cluster_centers_)

    # Display cluster count
    st.write("### Number of samples in each cluster:")
    st.write(df_cleaned['kmeans_cluster'].value_counts())

    # 2. Hierarchical Clustering (Agglomerative Clustering)

    st.write("### Hierarchical Clustering (Agglomerative Clustering)")

    # Perform Agglomerative Clustering (no 'affinity' argument needed for 'ward' linkage)
    agg_clust = AgglomerativeClustering(n_clusters=k_optimal, linkage='ward')
    agg_clust_labels = agg_clust.fit_predict(scaled_data)

    # Add the cluster labels to the dataframe
    df_cleaned['agg_clust_label'] = agg_clust_labels

    # Dendrogram Visualization
    plt.figure(figsize=(10, 8))
    linked = linkage(scaled_data, method='ward')
    dendrogram(linked, orientation='top', labels=df_cleaned.index.tolist(), distance_sort='descending', show_leaf_counts=True)
    plt.title('Dendrogram for Hierarchical Clustering')
    plt.xlabel('Patients')
    plt.ylabel('Euclidean Distance')
    st.pyplot(plt)

    # Visualize clusters from Agglomerative Clustering using PCA (2D plot)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=pca_components[:, 0], y=pca_components[:, 1], hue=df_cleaned['agg_clust_label'], palette='Set2', s=100, alpha=0.7)
    plt.title('Agglomerative Clustering (2D PCA Visualization)')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    st.pyplot(plt)

    # Display cluster count for Agglomerative Clustering
    st.write("### Number of samples in each hierarchical cluster:")
    st.write(df_cleaned['agg_clust_label'].value_counts())

    # Analyze and print cluster characteristics (optional)
    st.write("### Cluster Characteristics Analysis (for K-Means and Agglomerative Clustering)")
    # You can compare clusters for different variables like 'age', 'chol', etc.
    for cluster_label in range(k_optimal):
        st.write(f"Cluster {cluster_label} characteristics:")
        st.write(df_cleaned[df_cleaned['kmeans_cluster'] == cluster_label].describe())
