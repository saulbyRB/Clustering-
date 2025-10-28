"""
==============================================================================
Project: Gaussian Mixture Model (GMM) Implementation
Author(s): Lucas Miralles, Saúl de los Reyes
Date: 2/15/25
Description:
    This script implements the Gaussian Mixture Model (GMM) using the 
    Expectation-Maximization (EM) algorithm. GMM is a probabilistic model 
    that assumes that the data is generated from a mixture of several 
    Gaussian distributions with unknown parameters. The algorithm iterates 
    between the Expectation step (E-step) and the Maximization step (M-step) 
    to estimate the parameters of the Gaussians.

    For further mathematical explanation, please refer to:
    https://en.wikipedia.org/wiki/Mixture_model#Gaussian_mixture_model
    
    See a more complete and detailed implementation in scikit-learn:
    https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/mixture/_gaussian_mixture.py
    
Copyright (c) 2025, Lucas Miralles, Saúl de los Reyes. All rights reserved.

License:
    This project is licensed under the MIT License - see the LICENSE file for details.

==============================================================================
"""

import numpy as np
from scipy.stats import multivariate_normal
from sklearn.cluster import KMeans

class GMM:
    """
    Gaussian Mixture Model (GMM) implemented using the Expectation-Maximization (EM) algorithm.

    Parameters
    ----------
    n_components : int, default=1
        Number of Gaussian clusters.
    max_iter : int, default=100
        Maximum number of iterations for the EM algorithm.
    tol : float, default=1e-3
        Convergence threshold for the log-likelihood.
    random_state : int, optional
        Random seed for reproducibility.
    init_type : str, default='random'
        Initialization method for the means. Options are 'random' or 'kmeans'.

    Attributes
    ----------
    weights_ : `numpy.ndarray` of shape (n_components,)
        Mixture weights for each Gaussian component.
    means_ : `numpy.ndarray` of shape (n_components, n_features)
        Means of the Gaussian components.
    covariances_ : `numpy.ndarray` of shape (n_components, n_features, n_features)
        Covariance matrices of the Gaussian components.
    gamma_ : `numpy.ndarray` of shape (num_samples, n_components)
        Responsibility matrix.
    """

    def __init__(self, n_components=1, max_iter=100, tol=1e-3, random_state=None, init_type='random'):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.init_type = init_type
        
        self.weights_ = None  # Mixture weights (pi)
        self.means_ = None  # Means (mu)
        self.covariances_ = None  # Covariances (sigma)
        self.gamma_ = None # Responsibility matrix
        self.num_samples = None # Number of instances in dataset (X.shape[0])
        self.n_features = None  # Number of features (X.shape[1])

        # Initialize random number generator
        self.rng = np.random.default_rng(self.random_state)
        
    def _initialize_parameters(self, X):
        """
        Initializes the parameters of the GMM model.

        Parameters
        ----------
            X : ndarray of shape (num_samples, n_features)
            Input dataset.

        Raises:
            ValueError: If the initialization type is not 'random' or 'kmeans'.
        """
        self.num_samples, self.n_features = X.shape
        if self.init_type == 'random':
            self.means_ = X[self.rng.choice(self.num_samples, self.n_components, replace=False)]
        elif self.init_type == 'kmeans':
            kmeans = KMeans(n_clusters=self.n_components, random_state=self.random_state)
            self.means_ = kmeans.fit(X)
        else:
            raise ValueError("Initialization type must be 'random' or 'kmeans'")
        
        self.covariances_ = np.array([np.eye(self.n_features) * np.var(X, axis=0) for _ in range(self.n_components)])
        self.weights_ = np.ones(self.n_components) / self.n_components
        self.gamma_ = np.zeros((self.num_samples, self.n_components)) # Responsibility matrix

    def fit(self, X):
        """
        Fits the GMM model to the given dataset using the Expectation-Maximization algorithm.

        Parameters
        ----------
        X : ndarray of shape (num_samples, n_features)
            Input dataset.
        """
        self._initialize_parameters(X)

        prev_log_likelihood = None

        # EM algorithm loop
        for _ in range(self.max_iter):
            
            # Permute data for each iteration
            perm_indices = self.rng.permutation(self.num_samples)
            X = X[perm_indices]
                
            self._e_step(X)
            self._m_step(X)
            log_likelihood = self._log_likelihood(X)

            # Check for convergence
            if prev_log_likelihood is not None and abs(log_likelihood - prev_log_likelihood) < self.tol:
                break

            prev_log_likelihood = log_likelihood

    def predict(self, X):
        """
        Assigns each data point to the most probable Gaussian component.

        Parameters
        ----------
        X : ndarray of shape (num_samples, n_features)
            Input dataset.

        Returns
        -------
        labels : ndarray of shape (num_samples,)
            Cluster assignments for each data point.
        """
        responsibilities = np.zeros((self.num_samples, self.n_components))

        for i in range(self.n_components):
            responsibilities[:, i] = self.weights_[i] * multivariate_normal.pdf(
                X, mean=self.means_[i], cov=self.covariances_[i]
            )

        return np.argmax(responsibilities, axis=1)

    def _e_step(self, X):
        """Performs the Expectation (E) step of the EM algorithm."""
        for i in range(self.n_components):
            self.gamma_[:, i] = self.weights_[i] * multivariate_normal.pdf(
                X, mean=self.means_[i], cov=self.covariances_[i]
            )

        # Normalize responsibilities
        self.gamma_ /= np.sum(self.gamma_, axis=1, keepdims=True)

    def _m_step(self, X):
        """Performs the Maximization (M) step of the EM algorithm."""      
        N_k = np.sum(self.gamma_, axis=0)

        # Update mixture weights
        self.weights_ = N_k / self.num_samples

        # Update means
        self.means_ = np.dot(self.gamma_.T, X) / N_k[:, None]

        # Update covariance matrices
        for i in range(self.n_components):
            diff = X - self.means_[i]
            self.covariances_[i] = (self.gamma_[:, i, None] * diff).T @ diff / N_k[i]
            self.covariances_[i] += 1e-6 * np.eye(X.shape[1])  # Regularization

    def _log_likelihood(self, X):
        """
        Computes the log-likelihood of the dataset under the current model parameters.

        Parameters
        ----------
        X : ndarray of shape (num_samples, n_features)
            Input dataset.

        Returns
        -------
        np.array
            Log-likelihood value for each .
        """
        likelihood = np.zeros(self.num_samples)
        for i in range(self.n_components):
            likelihood += self.weights_[i] * multivariate_normal.pdf(X, self.means_[i], self.covariances_[i])
        return np.sum(np.log(likelihood))