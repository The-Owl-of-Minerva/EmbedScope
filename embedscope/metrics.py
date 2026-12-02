"""Evaluate clusters separately from low-dimensional visual projections."""
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.manifold import trustworthiness

def evaluate(matrix, groups, truth=None, seed=42):
    groups = np.asarray(groups)
    keep = groups != -1
    labels = groups[keep]
    count = len(np.unique(labels))
    out = {"clusters": count, "noise_fraction": float(1 - keep.mean()), "silhouette": None, "ari": None, "nmi": None}
    if 2 <= count < len(labels):
        out["silhouette"] = float(silhouette_score(matrix[keep], labels, metric="cosine", sample_size=min(1500,len(labels)), random_state=seed))
    if truth is not None:
        # External metrics include noise as an assigned label; report noise separately.
        out["ari"] = float(adjusted_rand_score(truth, groups))
        out["nmi"] = float(normalized_mutual_info_score(truth, groups))
    return out

def projection_quality(matrix, coordinates, seed=42, max_samples=1000):
    n = matrix.shape[0]
    if n < 4:
        return None
    ids = np.random.default_rng(seed).choice(n, min(n,max_samples), replace=False)
    return float(trustworthiness(matrix[ids], coordinates[ids], n_neighbors=min(10,(len(ids)-1)//2), metric="cosine"))
