"""Unsupervised clustering independent of display coordinates by default."""
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize
from .reduction import compact

def cluster(matrix, method="K-Means", k=5, eps=0.35, min_samples=5, seed=42):
    if method in ("K-Means", "GMM") and not 2 <= k < matrix.shape[0]:
        raise ValueError("Choose 2 <= clusters < number of documents.")
    if method == "K-Means":
        return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(normalize(matrix))
    if method == "GMM":
        return GaussianMixture(n_components=k, covariance_type="diag", reg_covar=1e-5, random_state=seed).fit_predict(compact(matrix, seed))
    if method == "DBSCAN":
        return DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit_predict(matrix)
    raise ValueError(f"Unknown clustering method: {method}")
