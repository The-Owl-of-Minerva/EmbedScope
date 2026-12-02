"""Centroid, mixture, hierarchical, graph and density clustering."""
import numpy as np
from sklearn.cluster import (KMeans, MiniBatchKMeans, DBSCAN, OPTICS, AgglomerativeClustering, Birch, SpectralClustering)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize
from .reduction import compact

CLUSTERINGS = ('K-Means', 'GMM', 'DBSCAN', 'Mini-batch K-Means', 'Agglomerative (Ward)', 'Agglomerative (average)', 'BIRCH', 'Spectral', 'OPTICS')
DENSITY_METHODS = ('DBSCAN', 'OPTICS')

def cluster(matrix, method='K-Means', k=5, eps=0.35, min_samples=5, seed=42):
    n = matrix.shape[0]
    if method not in DENSITY_METHODS and not 2 <= k < n:
        raise ValueError('Choose 2 <= clusters < number of documents.')
    if method in DENSITY_METHODS and not 2 <= min_samples <= n:
        raise ValueError('Minimum samples must be between 2 and the document count.')
    if method == 'K-Means':
        return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(normalize(matrix))
    if method == 'Mini-batch K-Means':
        return MiniBatchKMeans(n_clusters=k, n_init=10, batch_size=min(256,n), random_state=seed).fit_predict(normalize(matrix))
    if method == 'GMM':
        return GaussianMixture(n_components=k, covariance_type='diag', reg_covar=1e-5, random_state=seed).fit_predict(compact(matrix, seed))
    if method == 'DBSCAN':
        return DBSCAN(eps=eps, min_samples=min_samples, metric='cosine').fit_predict(matrix)
    if method == 'OPTICS':
        return OPTICS(min_samples=min_samples, metric='cosine', algorithm='brute', cluster_method='xi', xi=0.05).fit_predict(matrix)
    if method == 'Agglomerative (Ward)':
        return AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(compact(matrix, seed))
    if method == 'Agglomerative (average)':
        # sklearn's cosine linkage cannot accept zero vectors directly.
        from sklearn.metrics.pairwise import cosine_distances
        distances = cosine_distances(matrix)
        np.fill_diagonal(distances, 0)
        return AgglomerativeClustering(n_clusters=k, linkage='average', metric='precomputed').fit_predict(distances)
    if method == 'BIRCH':
        features = compact(matrix, seed)
        # Scale the threshold to the corpus geometry, including 2D projections.
        spread = np.median(np.linalg.norm(features - features.mean(axis=0), axis=1))
        return Birch(n_clusters=k, threshold=max(float(spread) * 0.1, 1e-6)).fit_predict(features)
    if method == 'Spectral':
        return SpectralClustering(n_clusters=k, affinity='nearest_neighbors', n_neighbors=min(15,n-1), assign_labels='kmeans', random_state=seed).fit_predict(compact(matrix, seed))
    raise ValueError(f'Unknown clustering method: {method}')
