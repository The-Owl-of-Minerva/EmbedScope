"""Regression tests for the expanded methods and shared experiment API."""
import numpy as np
import pytest
from scipy import sparse
from embedscope.datasets import load_demo
from embedscope.embeddings import TextEmbedder, CORE_EMBEDDINGS
from embedscope.reduction import project, CORE_PROJECTIONS
from embedscope.clustering import cluster, CLUSTERINGS
from embedscope.retrieval import retrieve, RETRIEVAL_METHODS
from embedscope.benchmark import run_benchmark
from embedscope.metrics import evaluate

@pytest.fixture(scope='module')
def corpus():
    return load_demo()

@pytest.fixture(scope='module')
def fitted(corpus):
    encoder = TextEmbedder()
    return encoder, encoder.fit_transform(corpus.text)

@pytest.mark.parametrize('method', CORE_EMBEDDINGS)
def test_representation(method, corpus):
    encoder = TextEmbedder(method, seed=17)
    matrix = encoder.fit_transform(corpus.text)
    query = encoder.transform([corpus.text.iloc[0]])
    assert matrix.shape[0] == len(corpus)
    assert query.shape == (1,matrix.shape[1])
    assert np.isfinite(matrix.data if sparse.issparse(matrix) else matrix).all()
    assert len(retrieve(encoder, matrix, corpus.text.iloc[0], 3)) == 3

@pytest.mark.parametrize('method', CORE_PROJECTIONS)
@pytest.mark.parametrize('dims', [2,3])
def test_projection_shapes(method, dims, fitted):
    _,matrix=fitted
    coords=project(matrix, method, dims)
    assert coords.shape == (matrix.shape[0], dims)
    assert np.isfinite(coords).all()

@pytest.mark.parametrize('method', CLUSTERINGS)
@pytest.mark.parametrize('space', ['original','projected'])
def test_cluster_spaces(method, space, fitted):
    _,matrix=fitted
    x=matrix if space=='original' else project(matrix,'SVD')
    labels=cluster(x,method,k=5)
    assert labels.shape == (x.shape[0],)
    assert np.isfinite(labels).all()
    assert 0 <= evaluate(x,labels)['noise_fraction'] <= 1

@pytest.mark.parametrize('method', RETRIEVAL_METHODS)
def test_retrieval_scores(method,fitted):
    encoder,matrix=fitted
    hits=retrieve(encoder,matrix,'space telescope',5,method)
    assert len(hits)==5 and len({i for i,_ in hits})==5
    assert all(np.isfinite(s) for _,s in hits)
    assert all(a[1]>=b[1] for a,b in zip(hits,hits[1:]))
    assert retrieve(encoder,matrix,'zzzznonword',5,method)==[]

def test_benchmark_algorithm(corpus):
    result=run_benchmark(corpus,['TF-IDF','LSA'],['SVD','Random projection'],algorithm='Agglomerative (average)')
    assert len(result)==4
    assert set(result.algorithm)=={'Agglomerative (average)'}
    assert result.trustworthiness.between(0,1).all()
