"""Reproducible model comparisons on a shared corpus; no label-driven fitting."""
from time import perf_counter
import pandas as pd
from .embeddings import TextEmbedder
from .clustering import cluster
from .reduction import project
from .metrics import evaluate, projection_quality

def run_benchmark(frame, embeddings=("TF-IDF",), projections=("SVD", "PCA"), k=5, seed=42, algorithm="K-Means"):
    rows = []
    truth = frame.label.to_numpy() if "label" in frame else None
    for method in embeddings:
        start = perf_counter()
        matrix = TextEmbedder(method, seed=seed).fit_transform(frame.text)
        groups = cluster(matrix, algorithm, k=k, seed=seed)
        original = evaluate(matrix, groups, truth, seed)
        embedding_cluster_seconds = perf_counter() - start
        for projection in projections:
            start = perf_counter()
            coords = project(matrix, projection, seed=seed)
            projected = cluster(coords, algorithm, k=k, seed=seed)
            projected_scores = evaluate(coords, projected, truth, seed)
            rows.append({"embedding":method, "algorithm":algorithm, "projection":projection, "documents":len(frame), "dimensions":matrix.shape[1], "seed":seed, **original,
                         "projected_ari":projected_scores["ari"], "projected_nmi":projected_scores["nmi"], "projected_silhouette":projected_scores["silhouette"],
                         "trustworthiness":projection_quality(matrix,coords,seed), "embedding_cluster_seconds":embedding_cluster_seconds, "projection_evaluation_seconds":perf_counter()-start})
    return pd.DataFrame(rows)
