"""Dimensionality reduction with optional sparse-feature precompression."""
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD, FastICA
from sklearn.manifold import TSNE, Isomap, SpectralEmbedding
from sklearn.random_projection import GaussianRandomProjection

CORE_PROJECTIONS = ('SVD', 'PCA', 't-SNE', 'Random projection', 'ICA', 'Isomap', 'Spectral embedding')
PROJECTIONS = CORE_PROJECTIONS + ('UMAP',)

def compact(matrix, seed=42, max_dim=50):
    n, p = matrix.shape
    k = min(max_dim, n - 1, p - 1)
    if k < 1:
        return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    if sparse.issparse(matrix) or p > max_dim:
        return TruncatedSVD(n_components=k, random_state=seed).fit_transform(matrix)
    return np.asarray(matrix)

def project(matrix, method='SVD', dimensions=2, seed=42):
    n, p = matrix.shape
    if dimensions not in (2, 3) or n < dimensions + 1 or p < dimensions:
        raise ValueError('Projection requires enough documents and features for 2D/3D.')
    if method == 'SVD':
        return TruncatedSVD(n_components=dimensions, random_state=seed).fit_transform(matrix)
    if method == 'PCA':
        dense = matrix.toarray() if sparse.issparse(matrix) else matrix
        return PCA(n_components=dimensions, random_state=seed).fit_transform(dense)
    if method == 'Random projection':
        return GaussianRandomProjection(n_components=dimensions, random_state=seed).fit_transform(matrix)
    features = compact(matrix, seed)
    if method == 'ICA':
        if features.shape[1] < dimensions or np.linalg.matrix_rank(features - features.mean(axis=0)) < dimensions:
            raise ValueError('ICA requires enough independent feature directions.')
        return FastICA(n_components=dimensions, whiten='unit-variance', max_iter=1000, random_state=seed).fit_transform(features)
    if method == 'Isomap':
        return Isomap(n_components=dimensions, n_neighbors=min(15,n-1)).fit_transform(features)
    if method == 'Spectral embedding':
        if n < dimensions + 2:
            raise ValueError('Spectral embedding needs at least dimensions + 2 documents.')
        return SpectralEmbedding(n_components=dimensions, n_neighbors=min(15,n-1), random_state=seed).fit_transform(features)
    if method == 't-SNE':
        return TSNE(n_components=dimensions, perplexity=min(30, max(2, (n-1)//3)), init='random', learning_rate='auto', random_state=seed).fit_transform(features)
    if method == 'UMAP':
        try:
            from umap import UMAP
        except ImportError as exc:
            raise ImportError("Install UMAP: pip install -e '.[umap]'") from exc
        return UMAP(n_components=dimensions, n_neighbors=min(15,n-1), metric='cosine', init='random', random_state=seed, n_jobs=1).fit_transform(features)
    raise ValueError(f'Unknown projection: {method}')
