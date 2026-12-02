"""Data loading with deterministic sampling and explicit provenance."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_20newsgroups

CATEGORIES = ["comp.graphics", "rec.sport.baseball", "sci.med", "sci.space", "talk.politics.misc"]
DEMO_PATH = Path(__file__).resolve().parent / "data" / "demo.csv"

def clean_frame(frame: pd.DataFrame, text_col: str, label_col: str | None = None, limit: int = 2000, seed: int = 42) -> pd.DataFrame:
    if text_col not in frame or (label_col is not None and label_col not in frame):
        raise ValueError("Selected columns do not exist.")
    if text_col == label_col:
        raise ValueError("Text and label columns must differ.")
    data = pd.DataFrame({"text": frame[text_col].fillna("").astype(str).str.strip()})
    if label_col is not None:
        data["label"] = frame[label_col].fillna("Unknown").astype(str)
    data = data[data.text.str.len() > 0].drop_duplicates(subset="text")
    if len(data) > limit:
        data = data.sample(limit, random_state=seed)
    return data.reset_index(drop=True)

def load_demo() -> pd.DataFrame:
    return pd.read_csv(DEMO_PATH)

def load_newsgroups(limit: int = 1000, seed: int = 42) -> pd.DataFrame:
    corpus = fetch_20newsgroups(subset="all", categories=CATEGORIES,
        remove=("headers", "footers", "quotes"), shuffle=True, random_state=seed)
    frame = pd.DataFrame({"text": corpus.data, "label": np.asarray(corpus.target_names)[corpus.target]})
    return clean_frame(frame, "text", "label", limit, seed)

def load_python_docs(limit: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Real offline corpus: public function/class docstrings from Python's standard library.

    Module membership is a weak reference label, not a human-annotated semantic topic.
    The exact corpus varies with the Python version.
    """
    import importlib
    import inspect
    rows = []
    for name in ("statistics", "pathlib", "datetime", "itertools", "re", "json"):
        module = importlib.import_module(name)
        for symbol, obj in inspect.getmembers(module):
            if symbol.startswith("_") or not (inspect.isroutine(obj) or inspect.isclass(obj)):
                continue
            if not (getattr(obj, "__module__", "") or "").split(".")[0] == name:
                continue
            doc = inspect.getdoc(obj)
            if doc and len(doc) >= 40:
                rows.append({"text": doc, "label": name})
    return clean_frame(pd.DataFrame(rows), "text", "label", limit, seed)
