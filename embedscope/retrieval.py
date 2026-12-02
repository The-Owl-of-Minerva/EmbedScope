"""Exact retrieval in the original fitted representation."""
import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel, euclidean_distances, manhattan_distances

RETRIEVAL_METHODS = ('Cosine', 'Dot product', 'Euclidean', 'Manhattan')

def retrieve(embedder, matrix, query, top_k=5, method='Cosine'):
    if not query.strip():
        raise ValueError('Enter a nonempty query.')
    q = embedder.transform([query])
    norm = sparse.linalg.norm(q) if sparse.issparse(q) else np.linalg.norm(q)
    if norm == 0:
        return []
    if method == 'Cosine':
        scores = cosine_similarity(q, matrix).ravel()
    elif method == 'Dot product':
        scores = linear_kernel(q, matrix).ravel()
    elif method == 'Euclidean':
        scores = 1 / (1 + euclidean_distances(q, matrix).ravel())
    elif method == 'Manhattan':
        scores = 1 / (1 + manhattan_distances(q, matrix).ravel())
    else:
        raise ValueError(f'Unknown retrieval method: {method}')
    order = np.argsort(-scores, kind='stable')[:max(1, min(int(top_k), len(scores)))]
    return [(int(i), float(scores[i])) for i in order]
