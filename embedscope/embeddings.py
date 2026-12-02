"""Fitted text representations with out-of-sample query transforms."""
from functools import lru_cache
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, HashingVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import normalize, Normalizer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CORE_EMBEDDINGS = ('TF-IDF', 'Bag of Words', 'Binary BoW', 'Character TF-IDF', 'Hashing', 'LSA')
EMBEDDINGS = CORE_EMBEDDINGS + ('Transformer',)

@lru_cache(maxsize=2)
def load_transformer(name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError("Install the transformer extra: pip install -e '.[transformer]'") from exc
    return SentenceTransformer(name, device="cpu", trust_remote_code=False)

class TextEmbedder:
    def __init__(self, method: str = 'TF-IDF', max_features: int = 6000, seed: int = 42):
        self.method, self.max_features, self.seed = method, max_features, seed
        self.model = None

    def fit_transform(self, texts):
        texts = list(texts)
        word = dict(max_features=self.max_features, ngram_range=(1, 2), dtype=np.float32, token_pattern=r'(?u)\b\w+\b')
        if self.method == 'TF-IDF':
            self.model = TfidfVectorizer(**word, sublinear_tf=True)
        elif self.method in ('Bag of Words', 'Binary BoW'):
            self.model = CountVectorizer(**word, binary=self.method == 'Binary BoW')
        elif self.method == 'Character TF-IDF':
            self.model = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=self.max_features, dtype=np.float32, sublinear_tf=True)
        elif self.method == 'Hashing':
            self.model = HashingVectorizer(n_features=self.max_features, ngram_range=(1, 2), alternate_sign=False, norm='l2', dtype=np.float32, token_pattern=word['token_pattern'])
        elif self.method == 'LSA':
            vectorizer = TfidfVectorizer(**word, sublinear_tf=True)
            matrix = vectorizer.fit_transform(texts)
            k = min(100, matrix.shape[0]-1, matrix.shape[1]-1)
            if k < 2:
                raise ValueError('LSA requires at least three documents and vocabulary features.')
            svd = TruncatedSVD(n_components=k, random_state=self.seed)
            normalizer = Normalizer(copy=False)
            output = normalizer.fit_transform(svd.fit_transform(matrix))
            self.model = make_pipeline(vectorizer, svd, normalizer)
            return output
        elif self.method == 'Transformer':
            self.model = load_transformer(MODEL_NAME)
            return self.transform(texts)
        else:
            raise ValueError(f'Unknown embedding method: {self.method}')
        return self.model.fit_transform(texts)

    def transform(self, texts):
        if self.model is None:
            raise RuntimeError('Fit the embedder before transforming queries.')
        if self.method == 'Transformer':
            return normalize(self.model.encode(list(texts), batch_size=32, show_progress_bar=False, convert_to_numpy=True))
        return self.model.transform(list(texts))
