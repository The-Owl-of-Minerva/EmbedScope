"""Descriptive summaries for fitted experiments (no label-driven fitting)."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def cluster_profiles(frame, groups, top_n=6):
    groups = np.asarray(groups)
    if len(groups) != len(frame):
        raise ValueError('One cluster assignment is required per document.')
    vectorizer = TfidfVectorizer(stop_words='english', max_features=6000, ngram_range=(1, 2))
    try:
        weights = vectorizer.fit_transform(frame.text)
        terms = vectorizer.get_feature_names_out()
    except ValueError:
        weights = None
    rows = []
    for group in sorted(np.unique(groups)):
        mask = groups == group
        keywords = '—'
        if weights is not None:
            means = np.asarray(weights[mask].mean(axis=0)).ravel()
            indices = np.argsort(-means, kind='stable')[:top_n]
            keywords = ', '.join(terms[i] for i in indices if means[i] > 0) or '—'
        row = {'cluster': 'Noise' if group == -1 else f'Cluster {group}', 'documents': int(mask.sum()), 'share': float(mask.mean()), 'keywords': keywords}
        if 'label' in frame:
            counts = frame.loc[mask, 'label'].value_counts()
            row['most_common_reference'] = str(counts.index[0])
            row['reference_share'] = float(counts.iloc[0] / mask.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def interpret(scores, quality):
    lines = [f"The selected algorithm identified {scores['clusters']} non-noise clusters; {scores['noise_fraction']:.1%} of documents were marked as noise."]
    if scores['silhouette'] is not None:
        lines.append(f"Cosine silhouette = {scores['silhouette']:.3f}. Larger values indicate stronger cohesion and separation in the evaluated space; negative values indicate possible overlap or misassignment.")
    else:
        lines.append('Silhouette is undefined for this partition (fewer than two non-noise groups, or no valid within-group comparison).')
    if scores['ari'] is not None:
        lines.append(f"ARI = {scores['ari']:.3f}; NMI = {scores['nmi']:.3f}. These quantify agreement with the provided reference partition, not prediction accuracy.")
    else:
        lines.append('No reference labels are available, so ARI and NMI are not reported.')
    if quality is not None:
        lines.append(f"Projection trustworthiness = {quality:.3f}. This measures local neighborhood preservation, not cluster accuracy or global distance fidelity.")
    return lines
