"""
==============================================================================
Project: Util functions to visualize and compare clustering algorithms
Author(s): Lucas Miralles, Saúl de los Reyes
Date: 2/15/25
Description:
    This script provides tools to generate synthetic datasets, apply different clustering
    techniques (e.g., Spectral Clustering, Gaussian Mixture Models, Fuzzy C-Means),
    and plot the results for comparison.

    The main functionalities include:
    - Generating and visualizing synthetic datasets (Blobs, Circles, Moons).
    - Implementing cluster selection methods (Elbow Method, Silhouette Method, Gap Statistic).
    - Applying clustering algorithms and evaluating performance using several metrics.
    - Encapsulate visualizations in functions to explore clustering behavior dinamically.

Copyright (c) 2025, Lucas Miralles, Saúl de los Reyes. All rights reserved.

License:
    This project is licensed under the MIT License - see the LICENSE file for details.

==============================================================================
"""
from tqdm import tqdm
from tabulate import tabulate
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.decomposition import KernelPCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import shuffle
from sklearn.preprocessing import normalize
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from typing import Type, Dict, Any, Tuple, Optional
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.cluster import SpectralClustering
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, adjusted_rand_score,
    calinski_harabasz_score, completeness_score, v_measure_score,
    accuracy_score)
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from sklearn.mixture import GaussianMixture
from GMM import GMM
from sklearn.base import ClusterMixin
from fcmeans import FCM # https://github.com/omadson/fuzzy-c-means/tree/master
from FuzzyCMeans import FuzzyCMeans
from sklearn.model_selection import ParameterGrid

import warnings
warnings.filterwarnings("ignore", message="Graph is not fully connected")

# Function to generate synthetic datasets
def generate_data(dataset, noise=0.1):
    n_samples = 900
    if dataset == "Blobs":
        return make_blobs(n_samples=n_samples,
                          centers=3,
                          cluster_std=np.array([20.0, 10.0, 15.0]) * noise,
                          random_state=1999)
    elif dataset == "Circles":
        return make_circles(n_samples=n_samples, factor=0.5, noise=noise, random_state=1999)
    elif dataset == "Moons":
        return make_moons(n_samples=n_samples, noise=noise, random_state=1999)

def plot_clusters_side_by_side(X, centers1, labels1, centers2, labels2, title1, title2):
    """
    Plots clustering results side by side for visual comparison.

    Args:
        X (ndarray): Data points.
        centers1 (ndarray): Cluster centers of the first model.
        labels1 (ndarray): Cluster labels of the first model.
        centers2 (ndarray): Cluster centers of the second model.
        labels2 (ndarray): Cluster labels of the second model.
        title1 (str): Title for the first subplot.
        title2 (str): Title for the second subplot.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    # Subplot for first implementation
    axes[0].scatter(X[:, 0], X[:, 1], c=labels1, cmap="viridis")
    axes[0].scatter(centers1[:, 0], centers1[:, 1], c="red", marker="X", s=200, label="Centers")
    axes[0].set_title(title1)
    axes[0].set_xlabel("Feature 1")
    axes[0].set_ylabel("Feature 2")
    axes[0].legend()

    # Subplot for second implementation
    axes[1].scatter(X[:, 0], X[:, 1], c=labels2, cmap="viridis")
    axes[1].scatter(centers2[:, 0], centers2[:, 1], c="red", marker="X", s=200, label="Centers")
    axes[1].set_title(title2)
    axes[1].set_xlabel("Feature 1")
    axes[1].set_ylabel("Feature 2")
    axes[1].legend()

    plt.tight_layout()
    plt.show()


# Function to compare Fuzzy C-Means implementations and plot results
def compare_fuzzy_cmeans(dataset, n_clusters, noise, fuzziness):
    """
    Compares the performance of the custom FuzzyCMeans implementation and f-cmeans.

    Args:
        dataset (str): Type of dataset ("Blobs", "Circles", "Moons").
        n_components (int): Number of Gaussian components (clusters).
        noise (float): Noise level in the dataset.

    Returns:
        None. Displays side-by-side clustering results and prints cluster details.
    """
    # Generate dataset
    X, _ = generate_data(dataset, noise)

    # Apply custom Fuzzy C-Means implementation
    fcm_custom = FuzzyCMeans(n_clusters=n_clusters, m=fuzziness, random_state=42)
    fcm_custom.fit(X)
    fcm_custom_centers = fcm_custom.centers
    fcm_custom_labels = fcm_custom.predict(X)

    # Apply fcmeans library implementation
    fcm_library = FCM(n_clusters=n_clusters, m=fuzziness, random_state=42)
    fcm_library.fit(X)
    fcm_library_centers = fcm_library.centers
    fcm_library_labels = fcm_library.predict(X)

    # Plot both results side by side
    plot_clusters_side_by_side(
        X, fcm_custom_centers, fcm_custom_labels, 
        fcm_library_centers, fcm_library_labels, 
        "Fuzzy C-Means (Custom Implementation)", 
        "Fuzzy C-Means (Library Implementation)"
    )

    # Compare centers and labels
    print("Cluster Centers (Custom Implementation):")
    print(fcm_custom_centers)
    print("\nCluster Centers (fcmeans Library):")
    print(fcm_library_centers)

    # Analyze label distribution
    print("\nCluster Labels Distribution (Custom Implementation):")
    print(np.unique(fcm_custom_labels, return_counts=True))
    print("\nCluster Labels Distribution (fcmeans Library):")
    print(np.unique(fcm_library_labels, return_counts=True))

# Function to compare GMM implementations and plot results
def compare_gmm(dataset, n_components, noise):
    """
    Compares the performance of the custom GMM implementation and sklearn's GaussianMixture.

    Args:
        dataset (str): Type of dataset ("Blobs", "Circles", "Moons").
        n_components (int): Number of Gaussian components (clusters).
        noise (float): Noise level in the dataset.

    Returns:
        None. Displays side-by-side clustering results and prints cluster details.
    """
    # Generate dataset
    X, _ = generate_data(dataset, noise)

    # Apply sklearn GaussianMixture
    gmm_sklearn = GaussianMixture(n_components=n_components, random_state=42)
    gmm_sklearn.fit(X)
    sklearn_centers = gmm_sklearn.means_
    sklearn_labels = gmm_sklearn.predict(X)

    # Apply custom GMM implementation
    gmm_custom = GMM(n_components=n_components, random_state=42)
    gmm_custom.fit(X)
    gmm_custom_centers = gmm_custom.means_
    gmm_custom_labels = gmm_custom.predict(X)

    # Plot both results side by side
    plot_clusters_side_by_side(
        X, gmm_custom_centers, gmm_custom_labels, 
        sklearn_centers, sklearn_labels, 
        "GMM (Custom Implementation)", 
        "GMM (sklearn.mixture.GaussianMixture)"
    )

    # Compare cluster centers
    print("Cluster Centers (Custom GMM Implementation):")
    print(gmm_custom_centers)
    print("\nCluster Centers (sklearn GaussianMixture):")
    print(sklearn_centers)

    # Analyze label distribution
    print("\nCluster Labels Distribution (Custom GMM Implementation):")
    print(np.unique(gmm_custom_labels, return_counts=True))
    print("\nCluster Labels Distribution (sklearn GaussianMixture):")
    print(np.unique(sklearn_labels, return_counts=True))

# Function to apply Spectral Clustering and plot results
def plot_spectral_clustering(dataset, n_clusters, noise, affinity, eigen_solver):
    X, _ = generate_data(dataset, noise)
    
    # Apply Spectral Clustering with selected parameters
    sc = SpectralClustering(n_clusters=n_clusters,
                            affinity=affinity,
                            eigen_solver=eigen_solver,
                            random_state=42
                            ).fit(X)
    labels = sc.labels_

    # Compute cluster centers manually
    centers = np.array([X[labels == i].mean(axis=0) for i in range(n_clusters)])

    # Plot results
    plt.figure(figsize=(6, 6))
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
    plt.scatter(centers[:, 0], centers[:, 1], c="red", marker="X", s=200, label="Centers")
    plt.title(f"Spectral Clustering on {dataset} (k={n_clusters})")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.show()

    # Display cluster centers and label distribution
    print("\nCluster Centers (Spectral Clustering - sklearn):")
    print(centers)

    print("\nCluster Labels Distribution (sklearn SpectralClustering):")
    print(np.unique(labels, return_counts=True))
    
def determine_optimal_clusters(X, method, algorithm="GaussianMixture", max_k=10):
    k_values = range(2, max_k + 1)

    if method == "Elbow Method":
        distortions = []
        for k in k_values:
            if algorithm == "FuzzyCMeans":
                model = FCM(n_clusters=k, random_state=42)
                model.fit(X)
                distortions.append(sum(np.min(cdist(X, model.centers, 'euclidean'), axis=1)) / X.shape[0])
            elif algorithm == "GaussianMixture":
                model = GaussianMixture(n_components=k, random_state=42).fit(X)
                distortions.append(sum(np.min(cdist(X, model.means_, 'euclidean'), axis=1)) / X.shape[0])
            elif algorithm == "SpectralClustering":
                model = SpectralClustering(n_clusters=k, random_state=42, affinity='rbf').fit(X)
                labels = model.labels_
                centers = np.array([X[labels == i].mean(axis=0) for i in range(k)])
                distortions.append(np.sum(np.min(cdist(X, centers, 'euclidean'), axis=1)) / X.shape[0])
        return k_values, distortions, "Distortion Score (Lower is better)"

    elif method == "Silhouette Method":
        silhouettes = []
        for k in k_values:
            if algorithm == "FuzzyCMeans":
                model = FCM(n_clusters=k, random_state=42)
                model.fit(X)
                labels = model.predict(X)
            elif algorithm == "SpectralClustering":
                model = SpectralClustering(n_clusters=k, random_state=42, affinity='nearest_neighbors').fit(X)
                labels = model.labels_
            elif algorithm == "GaussianMixture":
                model = GaussianMixture(n_components=k, random_state=42).fit(X)
                labels = model.predict(X)
            silhouettes.append(silhouette_score(X, labels))
        return k_values, silhouettes, "Silhouette Score (Higher is better)"

    elif method == "Gap Statistic":
        ref_disps = []
        disps = [] # Dispsions intra-cluster
        for k in k_values:
            if algorithm == "FuzzyCMeans":
                model = FCM(n_clusters=k, random_state=42)
                model.fit(X)
                disp = sum(np.min(cdist(X, model.centers, 'euclidean'), axis=1))
            elif algorithm == "GaussianMixture":
                model = GaussianMixture(n_components=k, random_state=42).fit(X)
                disp = sum(np.min(cdist(X, model.means_, 'euclidean'), axis=1))
            elif algorithm == "SpectralClustering":
                model = SpectralClustering(n_clusters=k, random_state=42, affinity='nearest_neighbors').fit(X)
                labels = model.labels_
                centers = np.array([X[labels == i].mean(axis=0) for i in range(k)])
                disp = np.sum(np.min(cdist(X, centers, 'euclidean'), axis=1))
            disps.append(disp)
            ref_disp = np.mean([
                sum(np.min(cdist(np.random.uniform(X.min(), X.max(), X.shape), 
                                 GaussianMixture(n_components=k, random_state=42).fit(X).means_, 
                                 'euclidean'), axis=1))
                for _ in range(10)
            ])
            ref_disps.append(ref_disp)
        gap = np.log(ref_disps) - np.log(disps)
        return k_values, gap, "Gap Score (Higher is better)"
    return None, None, ""

def plot_method_and_clusters(dataset, n_clusters, algorithm, metric, method, noise):
    X, y_true = generate_data(dataset, noise)

    k_values, scores, ylabel = determine_optimal_clusters(X, method, algorithm)
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(k_values, scores, marker='o', linestyle='-')
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel(ylabel)
    plt.title(f"{method} Evolution for Optimal k")
    
    if algorithm == "SpectralClustering":
        model = SpectralClustering(n_clusters=n_clusters, affinity='nearest_neighbors', random_state=42).fit(X)
        labels = model.labels_
        centers = np.array([X[labels == i].mean(axis=0) for i in range(n_clusters)])
    elif algorithm == "GaussianMixture":
        model = GaussianMixture(n_components=n_clusters, random_state=42).fit(X)
        labels = model.predict(X)
        centers = model.means_
    elif algorithm == "FuzzyCMeans":
        model = FCM(n_clusters=n_clusters, random_state=42)
        model.fit(X)
        labels = model.predict(X)
        centers = model.centers

    if metric == "Silhouette Score":
        score = silhouette_score(X, labels)
    elif metric == "Davies-Bouldin Index":
        score = davies_bouldin_score(X, labels)
    elif metric == "Adjusted Rand Index":
        score = adjusted_rand_score(y_true, labels)

    plt.subplot(1, 2, 2)
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
    plt.scatter(centers[:, 0], centers[:, 1], c="red", marker="X", s=200, label="Centers")
    plt.title(f"{algorithm} (k={n_clusters}) on {dataset} - {metric}: {score:.2f}")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.show()

def plot_clustering_with_metrics(dataset, n_clusters, algorithm, metric, noise):
    X, y_true = generate_data(dataset, noise)

    if algorithm == "SpectralClustering":
        model = SpectralClustering(n_clusters=n_clusters, affinity='nearest_neighbors', random_state=42).fit(X)
        labels = model.labels_
        centers = np.array([X[labels == i].mean(axis=0) for i in range(n_clusters)])
    elif algorithm == "GaussianMixture":
        model = GaussianMixture(n_components=n_clusters, random_state=42).fit(X)
        labels = model.predict(X)
        centers = model.means_
    elif algorithm == "FuzzyCMeans":
        model = FCM(n_clusters=n_clusters, random_state=42)
        model.fit(X)
        labels = model.predict(X)
        centers = model.centers

    # WARNING: Code below is not optimized for large datasets and is computationally expensive
    
    # Hungarian algorithm to match the labels with the true labels: O(n^3)
    
    # Reorder the tags to maximize matching with the actual tags
    cost_matrix = np.zeros((n_clusters, n_clusters), dtype=int)
    for i in range(n_clusters):
        for j in range(n_clusters):
            cost_matrix[i, j] = np.sum((labels == i) & (y_true == j))

    row_ind, col_ind = linear_sum_assignment(cost_matrix, maximize=True)
    
    # Reorder the tags according to the assignment found
    labels = np.array([col_ind[label] for label in labels])

    # Calculamos las métricas
    if metric == "Silhouette Score":
        score = silhouette_score(X, labels)
        score = (score + 1) / 2
    elif metric == "Davies-Bouldin Index":
        score = davies_bouldin_score(X, labels)
        score = 1 / (1 + score)
    elif metric == "Adjusted Rand Index":
        score = adjusted_rand_score(y_true, labels)
        score = (score + 0.5) / 1.5

    accuracy = accuracy_score(y_true, labels)
    classification_error = 1 - accuracy

    plt.figure(figsize=(12, 6))

    # Clustering plot with the selected algorithm
    plt.subplot(1, 2, 1)
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
    plt.scatter(centers[:, 0], centers[:, 1], c="red", marker="X", s=200, label="Centers")
    plt.title(f"{algorithm} on {dataset}")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()

    # Real labels plot
    plt.subplot(1, 2, 2)
    plt.scatter(X[:, 0], X[:, 1], c=y_true, cmap="viridis")
    plt.title(f"True Labels on {dataset}")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    
    plt.show()

    print(f"\n--- {algorithm} on {dataset} ---")
    print(f"{metric} (normalized [0-1]): {score:.5e}")
    print(f"Classification Error: {classification_error:.5e}")

class ClusteringMetrics:
    """Stores and normalizes evaluation metrics for clustering models.

    This class holds multiple clustering evaluation metrics, all of which are 
    normalized to the range [0,1] to ensure consistency in interpretation. 
    Higher values always indicate better clustering performance.

    Attributes:
        silhouette (float): Silhouette Score (internal metric).
            - Measures how similar an object is to its own cluster vs. other clusters.
            - Normalized as: (original_value + 1) / 2.
        davies_bouldin (float): Davies-Bouldin Index (internal metric).
            - Lower values indicate better clustering, so it is normalized as: 1 / (1 + original_value).
        rand_index (float): Adjusted Rand Index (external metric).
            - Evaluates clustering similarity to ground truth labels.
            - Normalized as: (original_value + 0.5) / 1.5.
        calinski_harabasz (float): Calinski-Harabasz Index (internal metric).
            - Measures cluster dispersion, normalized as: original_value / (1 + original_value).
        completeness (float): Completeness Score (external metric).
            - Measures whether all members of a given class are assigned to the same cluster.
        v_measure (float): V-Measure Score (external metric).
            - Harmonic mean of homogeneity and completeness.
        avg_score (float): Weighted average of all the normalized metrics.
    """

    def __init__(self, silhouette: float, davies_bouldin: float, rand_index: float,
                 calinski_harabasz: float, completeness: float, v_measure: float, avg_score: float) -> None:
        """Initializes ClusteringMetrics with all normalized scores.

        Args:
            silhouette (float): Normalized silhouette score.
            davies_bouldin (float): Normalized Davies-Bouldin index.
            rand_index (float): Normalized Adjusted Rand Index.
            calinski_harabasz (float): Normalized Calinski-Harabasz index.
            completeness (float): Completeness score.
            v_measure (float): V-measure score.
            avg_score (float): Final weighted average score.
        """
        self.silhouette = silhouette
        self.davies_bouldin = davies_bouldin
        self.rand_index = rand_index
        self.calinski_harabasz = calinski_harabasz
        self.completeness = completeness
        self.v_measure = v_measure
        self.avg_score = avg_score

    def __repr__(self) -> str:
        return (f"ClusteringMetrics(silhouette={self.silhouette:.4f}, "
                f"davies_bouldin={self.davies_bouldin:.4f}, "
                f"rand_index={self.rand_index:.4f}, "
                f"calinski_harabasz={self.calinski_harabasz:.4f}, "
                f"completeness={self.completeness:.4f}, "
                f"v_measure={self.v_measure:.4f}, "
                f"avg_score={self.avg_score:.4f})")



def evaluate_clustering(
    X: np.ndarray,
    y: np.ndarray,
    model_name: str,
    model: Type[ClusterMixin],
    params: Dict[str, Any]
) -> Tuple[Optional[ClusterMixin], Optional[np.ndarray], Optional['ClusteringMetrics']]:
    """
    Evaluates clustering models using multiple metrics and selects the best model.

    Args:
        X_train (ndarray): Training feature set.
        X_test (ndarray): Test feature set.
        y_train (ndarray): Training labels (only for external validation).
        y_test (ndarray): Test labels (only for external validation).
        model_name (str): Name of the clustering model.
        model (Type[ClusterMixin]): Clustering model class (e.g., GaussianMixture, SpectralClustering).
        params (Dict[str, Any]): Dictionary of hyperparameters for tuning.

    Returns:
        Tuple[Optional[ClusterMixin], Optional[npt.NDArray[np.int_]], Optional[ClusteringMetrics]]:
            - Best clustering model (or None if no model is found).
            - Predicted labels for X_test.
            - ClusteringMetrics object containing evaluation results.
    """

    best_score: float = -np.inf
    best_model: Optional[ClusterMixin] = None
    best_labels_pred: Optional[np.ndarray] = None
    best_metrics: Optional['ClusteringMetrics'] = None

    metrics_names = [
        'silhouette', 'davies_bouldin', 'rand_index', 
        'calinski_harabasz', 'completeness', 'v_measure'
    ]
    weight_factors = np.array([1 / 6] * 6)  # Equal weighting for all metrics

    # Iterate over hyperparameter combinations
    for param_set in tqdm(ParameterGrid(params), desc=f"Evaluating {model_name}"):
        # Instantiate and train the model
        cluster_model = model(**param_set, random_state=42)
        cluster_model.fit(X)

        # Predict labels
        if hasattr(cluster_model, 'predict'):
            labels_pred = cluster_model.predict(X)
        else:  # SpectralClustering or other models without `predict`
            labels_pred = cluster_model.fit_predict(X)

        # Compute metrics
        silhouette = silhouette_score(X, labels_pred)
        davies_bouldin = davies_bouldin_score(X, labels_pred)
        rand_index = adjusted_rand_score(y, labels_pred)
        calinski_harabasz = calinski_harabasz_score(X, labels_pred)
        completeness = completeness_score(y, labels_pred)
        v_measure = v_measure_score(y, labels_pred)

        # Normalize metrics
        rand_index_norm = (rand_index + 0.5) / 1.5
        silhouette_norm = (silhouette + 1) / 2
        davies_bouldin_norm = 1 / (1 + davies_bouldin)
        calinski_harabasz_norm = calinski_harabasz / (1 + calinski_harabasz)

        # Create an array of metrics
        metrics_values = np.array([
            silhouette_norm, davies_bouldin_norm, rand_index_norm,
            calinski_harabasz_norm, completeness, v_measure
        ])

        # Compute weighted average score
        avg_score = np.dot(weight_factors, metrics_values)

        # Update the best model if the current score is better
        if avg_score > best_score:
            best_score = avg_score
            best_model = cluster_model
            best_labels_pred = labels_pred
            best_metrics = ClusteringMetrics(
                silhouette_norm, davies_bouldin_norm, rand_index_norm,
                calinski_harabasz_norm, completeness, v_measure, avg_score
            )

    return best_model, best_labels_pred, best_metrics


def get_model_params(model, name):
    """Obtains the best parameters of the model, handling the special case of FCM."""
    if name == 'Fuzzy C-Means':
        return {
            "n_clusters": model.n_clusters,
            "max_iter": model.max_iter,
            "m": model.m,
            "error": model.error,
            "random_state": model.random_state,
            "trained": model.trained,
            "n_jobs": getattr(model, 'n_jobs', 'N/A'),
            "verbose": getattr(model, 'verbose', 'N/A'),
            "distance": getattr(model, 'distance', 'N/A'),
            "distance_params": getattr(model, 'distance_params', 'N/A')
        }
    else:
        return model.get_params() if hasattr(model, 'get_params') else "N/A"

def print_clustering_results(results):
    """Displays the assessment results in tabular format."""
    table = []
    for name, (model, labels, metrics) in results.items():
        #params = get_model_params(model, name)
        #params_str = "\n".join([f"{k}: {v}" for k, v in params.items()]) if isinstance(params, dict) else str(params)

        table.append([
            name, #params_str, 
            f"{metrics.silhouette:.4f}", f"{metrics.davies_bouldin:.4f}",
            f"{metrics.rand_index:.4f}", f"{metrics.calinski_harabasz:.4f}",
            f"{metrics.completeness:.4f}", f"{metrics.v_measure:.4f}",
            f"{metrics.avg_score:.4f}"
        ])
    
    headers = ["Model", "Silhouette", "Davies-Bouldin", "Rand Index",
               "Calinski-Harabasz", "Completeness", "V-Measure", "Overall Score"]
    
    print("\n" + tabulate(table, headers=headers, tablefmt="pretty"))

# Function to update the plot
def update_german_dataset_PCA_plot(x1_attribute, x2_attribute, X, best_model, data, y_true):
    """
    Plots the results of KernelPCA transformation and the original german dataset features.

    Parameters:
    - x1_attribute: str, feature for X-axis in original dataset plot.
    - x2_attribute: str, feature for Y-axis in original dataset plot.
    - X: ndarray, original dataset to normalize and transform.
    - best_model: trained clustering model to predict cluster labels.
    - data: DataFrame, original dataset.
    - y_true: array-like, true labels for coloring in plots.
    """

    # Normalize data
    X_norm = normalize(X)

    # Apply Kernel PCA
    gamma = 2  
    X_pca = KernelPCA(n_components=10, kernel='rbf',
                      gamma=gamma).fit_transform(X_norm, 2)

    # Predict cluster labels using the best found model
    if isinstance(best_model, SpectralClustering):
        y_pred = best_model.fit_predict(X_norm)
    else:
        y_pred = best_model.predict(X_norm)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Clusters in PCA space
    axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=y_pred, cmap='viridis')
    axes[0].set_xlabel('1st Principal Component', fontsize=12)
    axes[0].set_ylabel('2nd Principal Component', fontsize=12)
    axes[0].set_title('Clusters in PCA space')

    # Original feature space (true labels)
    axes[1].scatter(data[x1_attribute], data[x2_attribute], c=y_true, cmap='viridis')
    axes[1].set_xlabel(x1_attribute, fontsize=12)
    axes[1].set_ylabel(x2_attribute, fontsize=12)
    axes[1].set_title('Original Feature Space (True Labels)')

    # Original feature space (Clustered Labels)
    axes[2].scatter(data[x1_attribute], data[x2_attribute], c=y_pred, cmap='viridis')
    axes[2].set_xlabel(x1_attribute, fontsize=12)
    axes[2].set_ylabel(x2_attribute, fontsize=12)
    axes[2].set_title('Original Feature Space (Clustered Labels)')

    plt.show()

def analyze_feature_importance(results, X, feature_names):
    """
    Analyzes feature importance in clustering using three methods:
    1. Centroid-based feature contribution (for models with centroids).
    2. Permutation testing to assess the impact of feature shuffling.
    3. Decision tree-based feature importance based on cluster assignments.

    Parameters:
    - results: dict, containing trained clustering models, their labels, and metrics.
    - X: ndarray, the dataset features (scaled).
    - feature_names: list, the names of the dataset features.

    The function generates visualizations to compare feature importance across methods.
    """

    num_models = len(results)
    fig, axes = plt.subplots(num_models, 3, figsize=(18, min(5 * num_models, 20)))

    if num_models == 1:
        axes = np.expand_dims(axes, axis=0)  # Ensure correct indexing if only one model

    for i, (name, (model, labels, _)) in enumerate(results.items()):

        # --- 1. Centroid-based Feature Contribution ---
        centers = None
        if name == "GMM":
            centers = model.means_
        elif name == "Fuzzy C-Means":
            centers = model.centers
        elif name == "Spectral":
            n_clusters = len(set(labels))  # Get number of clusters
            centers = np.array([X[labels == j].mean(axis=0) for j in range(n_clusters)])

        if centers is not None:
            centroid_importance = np.abs(centers).mean(axis=0)
            sorted_idx = np.argsort(centroid_importance)
            
            axes[i, 0].barh(np.array(feature_names)[sorted_idx], centroid_importance[sorted_idx], color='skyblue')
            axes[i, 0].set_title(f"{name} - Centroid-Based Feature Contribution", fontsize=12)
            axes[i, 0].set_xlabel("Importance")
        else:
            axes[i, 0].axis("off")

        # --- 2. Permutation Testing ---
        baseline_score = silhouette_score(X, labels)
        permutation_importance = []

        for col in range(X.shape[1]):
            X_permuted = X.copy()
            X_permuted[:, col] = shuffle(X_permuted[:, col], random_state=42)
            permuted_score = silhouette_score(X_permuted, labels)
            permutation_importance.append(baseline_score - permuted_score)

        permutation_importance = np.array(permutation_importance)
        sorted_idx = np.argsort(permutation_importance)

        axes[i, 1].barh(np.array(feature_names)[sorted_idx], permutation_importance[sorted_idx], color='lightcoral')
        axes[i, 1].set_title(f"{name} - Permutation Feature Importance", fontsize=12)
        axes[i, 1].set_xlabel("Importance")

        # --- 3. Decision Tree Feature Importance ---
        tree = DecisionTreeClassifier(random_state=42)
        tree.fit(X, labels)
        tree_importance = tree.feature_importances_

        sorted_idx = np.argsort(tree_importance)

        axes[i, 2].barh(np.array(feature_names)[sorted_idx], tree_importance[sorted_idx], color='lightgreen')
        axes[i, 2].set_title(f"{name} - Decision Tree Feature Importance", fontsize=12)
        axes[i, 2].set_xlabel("Importance")

    plt.tight_layout()
    plt.show()

def cluster_summary(df, labels, target):
    """
    Calculate descriptive statistics for each cluster and add the count of true classes.

    Parameters:
    df (pd.DataFrame): DataFrame with the original data (without the cluster column).
    labels (array-like): Cluster labels assigned by the algorithm.
    target (str): The name of the column that contains the true classes in df.

    Returns:
    dict: A dictionary where each key is a cluster number, and its value is another dictionary with statistics:
        - For numeric variables: mean, median, and standard deviation.
        - For categorical variables: mode and unique values per cluster.
        - Total count of elements in the cluster.
        - Count of true classes in the cluster.
    """

    df = df.copy() 
    df["Cluster"] = labels  
    summary = {}  

    for cluster in np.unique(labels):  
        cluster_data = df[df["Cluster"] == cluster]  
        cluster_summary = {} 
        numeric_stats = []

        for col in df.columns:
            if col == "Cluster" or col == target:
                continue  

            if np.issubdtype(df[col].dtype, np.number): 
                mean = cluster_data[col].mean(skipna=True) 
                median = cluster_data[col].median(skipna=True) 
                std_dev = cluster_data[col].std(skipna=True)  
                numeric_stats.append(f"  - {col}:\n    - Media: {mean:.2f}\n"
                                     f"    - Mediana: {median:.2f}\n"
                                     f"    - Desviación estándar: {std_dev:.2f}\n")

        cluster_summary["numeric_stats"] = "\n".join(numeric_stats) if numeric_stats else "  No hay variables numéricas en este cluster."
        categorical_stats = []

        for col in df.columns:
            if col == "Cluster" or col == target:
                continue  

            if not np.issubdtype(df[col].dtype, np.number):  
                mode = cluster_data[col].mode().iloc[0] if not cluster_data[col].mode().empty else "No disponible"
                unique_values = ", ".join(map(str, cluster_data[col].unique())) if not cluster_data[col].isna().all() else "No disponible"

                categorical_stats.append(f"  - {col}:\n"
                                         f"    - Moda: {mode}\n"
                                         f"    - Valores únicos: {unique_values}\n")

        cluster_summary["categorical_stats"] = "\n".join(categorical_stats) if categorical_stats else "  No hay variables categóricas en este cluster."
        class_counts = cluster_data[target].value_counts(dropna=True).to_dict()  
        class_counts_str = "\n".join([f"    - {k}: {v}" for k, v in class_counts.items()])
        cluster_summary["class_counts"] = f"Conteo de clases verdaderas:\n{class_counts_str}"
        cluster_summary["count"] = f"Total de elementos en el cluster: {len(cluster_data)}"
        summary[cluster] = cluster_summary

    return summary 



