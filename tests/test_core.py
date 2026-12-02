import numpy as np
import pandas as pd
import pytest
from embedscope.datasets import load_demo, load_python_docs, clean_frame
from embedscope.embeddings import TextEmbedder
from embedscope.reduction import project
from embedscope.clustering import cluster
from embedscope.retrieval import retrieve
from embedscope.metrics import evaluate, projection_quality
from embedscope.benchmark import run_benchmark
from embedscope.visualization import scatter

@pytest.fixture(scope='module')
def fitted():
    frame=load_demo(); enc=TextEmbedder(); matrix=enc.fit_transform(frame.text)
    return frame,enc,matrix

def test_dataset():
    assert len(load_demo()) == 80
    docs=load_python_docs(); assert len(docs)>20 and docs.label.nunique()>=5
    frame=clean_frame(pd.DataFrame({'x':['a','a',' ',None,'b'],'y':[1,2,3,4,5]}),'x','y')
    assert frame.text.tolist()==['a','b']

def test_retrieval(fitted):
    frame,enc,matrix=fitted
    hits=retrieve(enc,matrix,'space telescope',3)
    assert len(hits)==3 and frame.label.iloc[hits[0][0]]=='Astronomy'
    assert hits[0][1]>=hits[-1][1]
    assert retrieve(enc,matrix,'zzzznonword')==[]
    with pytest.raises(ValueError): retrieve(enc,matrix,' ')

@pytest.mark.parametrize('method',['SVD','PCA','t-SNE'])
def test_projection(fitted,method):
    _,_,matrix=fitted
    coords=project(matrix,method)
    assert coords.shape==(80,2) and np.isfinite(coords).all()
    assert 0<=projection_quality(matrix,coords)<=1

@pytest.mark.parametrize('method',['K-Means','GMM','DBSCAN'])
def test_cluster(fitted,method):
    frame,_,matrix=fitted
    groups=cluster(matrix,method,k=5)
    assert len(groups)==len(frame)
    scores=evaluate(matrix,groups,frame.label)
    assert -1<=scores['ari']<=1 and 0<=scores['nmi']<=1
    assert 0<=scores['noise_fraction']<=1

def test_all_noise(fitted):
    _,_,matrix=fitted
    assert evaluate(matrix,np.full(len(matrix.toarray()),-1))['silhouette'] is None

def test_benchmark_and_plot(fitted):
    frame,_,matrix=fitted
    results=run_benchmark(frame,projections=['SVD'])
    assert len(results)==1 and 0<=results.trustworthiness.iloc[0]<=1
    coords=project(matrix,'SVD',3); fig=scatter(frame,coords,cluster(matrix))
    assert len(fig.data)>0


def test_cluster_profiles_and_insights(fitted):
    from embedscope.insights import cluster_profiles, interpret
    frame, _, matrix = fitted
    groups = cluster(matrix, k=5)
    summary = cluster_profiles(frame, groups)
    assert summary.documents.sum() == len(frame)
    assert np.isclose(summary.share.sum(), 1)
    assert summary.keywords.str.len().min() > 0
    assert 'most_common_reference' in summary
    unlabeled = cluster_profiles(frame[['text']], np.full(len(frame), -1))
    assert unlabeled.cluster.tolist() == ['Noise']
    assert 'most_common_reference' not in unlabeled
    assert any('No reference labels' in line for line in interpret(evaluate(matrix, np.full(len(frame), -1)), None))


def test_cluster_profiles_empty_vocabulary():
    from embedscope.insights import cluster_profiles
    frame = pd.DataFrame({'text': ['a', 'the', 'and']})
    summary = cluster_profiles(frame, [0, 0, -1])
    assert summary.documents.sum() == 3
    assert (summary.keywords == '—').all()
