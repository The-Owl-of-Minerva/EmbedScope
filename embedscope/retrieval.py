"""Exact cosine nearest-neighbor retrieval in the original representation."""
import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

def retrieve(embedder, matrix, query, top_k=5):
    if not query.strip():
        raise ValueError("Enter a nonempty query.")
    q = embedder.transform([query])
    norm = sparse.linalg.norm(q) if sparse.issparse(q) else np.linalg.norm(q)
    if norm == 0:
        return []  # no overlapping vocabulary for TF-IDF
    scores = cosine_similarity(q, matrix).ravel()
    order = np.argsort(-scores, kind="stable")[:max(1, min(int(top_k), len(scores)))]
    return [(int(i), float(scores[i])) for i in order]
