import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from scipy.cluster.hierarchy import linkage, fcluster

def distance_ratio(feature_matrix, labels):
    # Calculate pairwise distances between all samples
    distances = pairwise_distances(feature_matrix)
    # Get unique cluster labels
    unique_labels = np.unique(labels)
    # Initialize variables to compute intra-cluster and inter-cluster distances
    intra_cluster_distances = []
    inter_cluster_distances = []

    # Calculate intra-cluster distances
    for label in unique_labels:
        cluster_indices = np.where(labels == label)[0]
        cluster_distances = distances[np.ix_(cluster_indices, cluster_indices)]
        intra_cluster_distance = np.mean(cluster_distances) if len(cluster_indices) > 1 else 0
        intra_cluster_distances.append(intra_cluster_distance)

    # Calculate inter-cluster distances
    for i in range(len(unique_labels)):
        for j in range(i + 1, len(unique_labels)):
            cluster_i_indices = np.where(labels == unique_labels[i])[0]
            cluster_j_indices = np.where(labels == unique_labels[j])[0]
            inter_cluster_distance = np.mean(distances[np.ix_(cluster_i_indices, cluster_j_indices)])
            inter_cluster_distances.append(inter_cluster_distance)

    # Calculate average distances
    avg_intra_cluster_distance = np.mean(intra_cluster_distances) if intra_cluster_distances else 0
    avg_inter_cluster_distance = np.mean(inter_cluster_distances) if inter_cluster_distances else 0

    # Calculate the ratio
    ratio = avg_intra_cluster_distance / avg_inter_cluster_distance if avg_inter_cluster_distance > 0 else np.inf
    return ratio

def kmeans_clustering(feature_matrix, n_attempt='auto'):
    # Initialize the KMeans model
    kmeans = KMeans(n_clusters=4, n_init=n_attempt, random_state=42)
    # Fit the model to the feature matrix
    kmeans.fit(feature_matrix)
    # Get the labels for each sample
    labels = kmeans.labels_
    # Compute the metric
    ratio = distance_ratio(feature_matrix, labels)
    return ratio, labels

def gmm_clustering(feature_matrix, n_attempt='auto'):
    # Initialize the Gaussian Mixture Model
    gmm = GaussianMixture(n_components=4, n_init=n_attempt, random_state=42)
    # Fit the model to the feature matrix
    gmm.fit(feature_matrix)
    # Get the labels for each sample
    labels = gmm.predict(feature_matrix)
    # Compute the metric
    ratio = distance_ratio(feature_matrix, labels)
    return ratio, labels

def hierarchical_clustering(feature_matrix, fc_method='ward'):
    # Perform hierarchical clustering
    z = linkage(feature_matrix, method=fc_method)
    # Assign cluster labels
    labels = fcluster(z, 4, criterion='maxclust')
    # Compute the metric
    ratio = distance_ratio(feature_matrix, labels)
    return ratio, labels




