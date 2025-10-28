"""
==============================================================================
Project: Fuzzy Clustering Algorithm Implementation
Author(s): Lucas Miralles, Saúl de los Reyes
Date: 2/15/25
Description:
    This script implements Fuzzy C-means clustering, a soft clustering algorithm
    that allows data points to belong to multiple clusters with varying degrees
    of membership. The algorithm is commonly used for partitioning data into 
    clusters based on a similarity measure.

    For further mathematical explanation, please refer to:
    https://en.wikipedia.org/wiki/Fuzzy_clustering#Fuzzy_C-means_clustering
    
    See a more complete and detailed implementation in fuzzy-c-means:
    https://github.com/omadson/fuzzy-c-means/blob/master/fcmeans/main.py

Copyright (c) 2025, Lucas Miralles, Saúl de los Reyes. All rights reserved.

License:
    This project is licensed under the MIT License - see the LICENSE file for details.

==============================================================================
"""

import numpy as np
from scipy.linalg import norm
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

class FuzzyCMeans:
    """
    Fuzzy C-Means (FCM) clustering algorithm.

    Parameters:
    -----------
    n_clusters : int, default=10
        The number of clusters to form.
    max_iter : int, default=150
        The maximum number of iterations to perform.
    m : float, default=2
        The fuzziness parameter. A higher value indicates fuzzier clusters.
    tol : float, default=1e-5
        The convergence threshold. If the change in membership values
        is less than this, the algorithm stops.
    random_state : int, default=None
        Seed for random initialization of membership values.
    init_type : str, default='random'
        Initialization method for the membership values.
        Options are 'random', 'kmeans', 'distance', 'pca', or 'hard-soft'.
    
    Attributes
    ----------
    u : `numpy.ndarray` of shape (num_samples, n_clusters)
        Membership values for each data point.
    centers : `numpy.ndarray` of shape (n_clusters, n_features)
        Cluster centers.
    """

    def __init__(self, n_clusters=5, max_iter=150,
                 m=2, tol=1e-5, random_state=None, init_type="random"):
        self.u, self.centers = None, None
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.m = m
        self.tol = tol
        self.random_state = random_state
        self.init_type = init_type
        
        # Initialize random number generator
        self.rng = np.random.default_rng(self.random_state)

    def _initialize_parameters(self, X):
        """
        Initializes the parameters of the Fuzzy C-Means model.

        Parameters
        ----------
            X : ndarray of shape (num_samples, n_features)
            Input dataset.

        Raises:
            ValueError: If the initialization type is not
            'random', 'kmeans', 'distance', 'pca', or 'hard-soft'.
        """
        N, C = X.shape[0], self.n_clusters

        if self.init_type == "random":
            u = self.rng.uniform(size=(N, C))
            u /= u.sum(axis=1, keepdims=True)

        elif self.init_type == "kmeans":
            kmeans = KMeans(n_clusters=C, random_state=self.random_state).fit(X)
            labels = kmeans.labels_
            u = np.zeros((N, C))
            u[np.arange(N), labels] = 1
            u = u * 0.9 + self.rng.uniform(size=(N, C)) * 0.1
            u /= u.sum(axis=1, keepdims=True)

        elif self.init_type == "distance":
            centroids = X[self.rng.choice(N, C, replace=False)]
            distances = np.linalg.norm(
                X[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=2
                ) + 1e-6 # Add small value to avoid division by zero
            u = 1 / distances
            u /= u.sum(axis=1, keepdims=True)

        elif self.init_type == "pca":
            pca = PCA(n_components=1)
            X_pca = pca.fit_transform(X)
            u = np.exp(-np.abs(X_pca - np.median(X_pca)))
            u /= u.sum(axis=1, keepdims=True)

        elif self.init_type == "hard-soft":
            u = np.zeros((N, C))
            labels = self.rng.integers(0, C, size=N)
            u[np.arange(N), labels] = 1
            u = u * 0.8 + self.rng.uniform(size=(N, C)) * 0.2
            u /= u.sum(axis=1, keepdims=True)

        else:
            raise ValueError("Invalid initialization type. Use 'random', 'kmeans', 'distance', 'pca', or 'hard-soft'.")

        self.u = u

    def fit(self, X):
        """
        Fit the FCM model to the data.

        Parameters:
        -----------
        X : array-like, shape (num_samples, n_features)
            The input data to cluster.

        Returns:
        --------
        self : FCM
            The fitted FCM instance.
        """
        self._initialize_parameters(X)
        
        for _ in range(self.max_iter):
            u2 = self.u.copy()

            self.centers = self.next_centers(X, self.u)
            self.u = self.compute_membership(X, self.centers)

            # Stopping rule
            if norm(self.u - u2) < self.tol:
                break

        return self

    def next_centers(self, X, u):
        """
        Calculate the next cluster centers.

        Parameters:
        -----------
        X : array-like, shape (num_samples, n_features)
            The input data.
        u : array-like, shape (num_samples, n_clusters)
            The current membership values.

        Returns:
        --------
        centers : array-like, shape (n_clusters, n_features)
            The new cluster centers.
        """
        um = u ** self.m
        return (X.T @ um / np.sum(um, axis=0)).T

    def compute_membership(self, X, centers):
        """
        Compute the membership values for each data point.

        Parameters:
        -----------
        X : array-like, shape (num_samples, n_features)
            The input data.
        centers : array-like, shape (n_clusters, n_features)
            The cluster centers.

        Returns:
        --------
        u : array-like, shape (num_samples, n_clusters)
            The updated membership values.
        """
        # Compute the Euclidean distance between each point and the cluster centers
        distances = cdist(X, centers)

        # Avoid division by zero by replacing zero distances with a very small value
        # See: https://numpy.org/doc/stable/reference/generated/numpy.finfo.html
        distances = np.fmax(distances, np.finfo(np.float64).eps)

        # Compute the membership values using the fuzzy exponent
        exponent = 2 / (self.m - 1)
        inv_distances = distances ** (-exponent)

        # Normalize across clusters so that memberships sum to 1 for each sample
        return inv_distances / np.sum(inv_distances, axis=1, keepdims=True)


    def predict(self, X):
        """
        Predict the closest cluster for each sample in X.

        Parameters:
        -----------
        X : array-like, shape (num_samples, n_features)
            The input data.

        Returns:
        --------
        labels : array-like, shape (num_samples,)
            The index of the cluster each sample belongs to.
        """
        if len(X.shape) == 1:
            X = np.expand_dims(X, axis=0)

        u = self.compute_membership(X, self.centers)
        return np.argmax(u, axis=-1)