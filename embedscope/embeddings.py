"""Fitted representation objects also support out-of-sample queries."""
from functools import lru_cache
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

@lru_cache(maxsize=2)
def load_transformer(name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError("Install the transformer extra: pip install -e '.[transformer]'") from exc
    return SentenceTransformer(name, device="cpu", trust_remote_code=False)

class TextEmbedder:
    def __init__(self, method: str = "TF-IDF", max_features: int = 6000):
        self.method = method
        self.max_features = max_features
        self.model = None

    def fit_transform(self, texts):
        if self.method == "TF-IDF":
            self.model = TfidfVectorizer(max_features=self.max_features, ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32, token_pattern=r"(?u)\b\w+\b")
            return self.model.fit_transform(list(texts))
        if self.method == "Transformer":
            self.model = load_transformer(MODEL_NAME)
            return self.transform(texts)
        raise ValueError(f"Unknown embedding method: {self.method}")

    def transform(self, texts):
        if self.model is None:
            raise RuntimeError("Fit the embedder before transforming queries.")
        if self.method == "TF-IDF":
            return self.model.transform(list(texts))
        return normalize(self.model.encode(list(texts), batch_size=32, show_progress_bar=False, convert_to_numpy=True))
