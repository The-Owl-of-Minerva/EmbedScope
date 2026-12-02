"""Launch with: python -m streamlit run app.py"""
import pandas as pd
import streamlit as st
from embedscope.datasets import load_demo, load_newsgroups, load_python_docs, clean_frame
from embedscope.embeddings import TextEmbedder
from embedscope.reduction import project
from embedscope.clustering import cluster
from embedscope.retrieval import retrieve
from embedscope.metrics import evaluate, projection_quality
from embedscope.visualization import scatter
from embedscope.benchmark import run_benchmark

st.set_page_config(page_title="EmbedScope", page_icon="🔎", layout="wide")
st.title("EmbedScope")
st.caption("Representation Learning · Unsupervised Learning · Semantic Retrieval")
st.sidebar.header("Dataset")
source = st.sidebar.selectbox("Source", ["Python documentation (real, offline)","Offline demo (synthetic)","20 Newsgroups (download)","Upload CSV"])
limit = st.sidebar.slider("Maximum documents",100,2000,800,100)
seed = st.sidebar.number_input("Random seed",0,100000,42)

@st.cache_data(show_spinner=False)
def newsgroups(n, s):
    return load_newsgroups(n,s)

try:
    if source == "Python documentation (real, offline)":
        frame = load_python_docs(limit,seed)
        st.caption("Real standard-library docstrings; module membership is a weak reference label.")
    elif source == "Offline demo (synthetic)":
        frame = load_demo()
        st.info("Offline demonstration uses authored synthetic text, not real-world observations.")
    elif source == "20 Newsgroups (download)":
        if not st.sidebar.checkbox("Download / load real dataset"):
            st.info("Enable the download in the sidebar to load 20 Newsgroups."); st.stop()
        with st.spinner("Loading corpus..."):
            frame = newsgroups(limit,seed)
    else:
        uploaded = st.sidebar.file_uploader("CSV file", type="csv")
        if uploaded is None:
            st.info("Upload a CSV with a text column."); st.stop()
        raw = pd.read_csv(uploaded)
        text_col = st.sidebar.selectbox("Text column",list(raw.columns))
        labels = st.sidebar.selectbox("Optional reference labels",[None]+[x for x in raw.columns if x != text_col])
        frame = clean_frame(raw,text_col,labels,limit,seed)
except Exception as exc:
    st.error(f"Cannot load data: {exc}"); st.stop()
if len(frame) < 5:
    st.error("At least five unique nonempty documents are required."); st.stop()

st.sidebar.header("Experiment configuration")
embedding = st.sidebar.selectbox("Representation",["TF-IDF","Transformer"])
projection = st.sidebar.selectbox("Projection",["SVD","PCA","t-SNE","UMAP"])
dims = st.sidebar.radio("Display dimensions",[2,3],horizontal=True)
algorithm = st.sidebar.selectbox("Clustering",["K-Means","GMM","DBSCAN"])
k = st.sidebar.slider("Clusters",2,min(15,len(frame)-1),min(5,len(frame)-1)) if algorithm != "DBSCAN" else 5
eps = st.sidebar.slider("DBSCAN cosine radius",0.05,1.0,0.35,0.05) if algorithm == "DBSCAN" else 0.35
min_samples = st.sidebar.slider("DBSCAN minimum samples",2,min(15,len(frame)),5) if algorithm == "DBSCAN" else 5
space = st.sidebar.radio("Clustering space",["Original representation","Projected coordinates"])
config = (source,seed,embedding,projection,dims,algorithm,k,eps,min_samples,space,tuple(pd.util.hash_pandas_object(frame,index=False).tolist()))
if st.sidebar.button("Run analysis",type="primary"):
    try:
        with st.spinner("Fitting representations, projection and clusters..."):
            encoder = TextEmbedder(embedding)
            matrix = encoder.fit_transform(frame.text)
            coords = project(matrix,projection,dims,seed)
            target = matrix if space == "Original representation" else coords
            groups = cluster(target,algorithm,k,eps,min_samples,seed)
            scores = evaluate(target,groups,frame.label if "label" in frame else None,seed)
            quality = projection_quality(matrix,coords,seed)
        st.session_state["analysis"] = (config,encoder,matrix,coords,groups,scores,quality)
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
if "analysis" not in st.session_state or st.session_state["analysis"][0] != config:
    st.info("Choose settings and click Run analysis. Transformer and UMAP require optional dependencies; the Transformer model downloads on first use.")
    st.dataframe(frame.head(10),use_container_width=True); st.stop()
_,encoder,matrix,coords,groups,scores,quality = st.session_state["analysis"]
cols = st.columns(4)
for col,(name,val) in zip(cols,[("Documents",len(frame)),("Embedding dimensions",matrix.shape[1]),("Clusters",scores["clusters"]),("Projection trustworthiness",quality)]):
    col.metric(name,f"{val:.3f}" if isinstance(val,float) else ("N/A" if val is None else val))
explore,search,bench,docs = st.tabs(["Explore","Semantic search","Benchmark","Documents"])
with explore:
    color_by = st.radio("Color by",["cluster"]+(["label"] if "label" in frame else []),horizontal=True)
    st.plotly_chart(scatter(frame,coords,groups,color_by),use_container_width=True)
    st.caption(f"Cluster metrics measured in: {space}. Reference labels are used only for evaluation. Silhouette excludes DBSCAN noise; ARI/NMI include it.")
    mcols = st.columns(4)
    for col,key in zip(mcols,["silhouette","ari","nmi","noise_fraction"]):
        val=scores[key]; col.metric(key.upper(),"N/A" if val is None else f"{val:.3f}")
with search:
    query = st.text_input("Semantic query",placeholder="e.g. space telescope")
    top = st.slider("Results",1,min(20,len(frame)),min(5,len(frame)))
    if query.strip():
        hits = retrieve(encoder,matrix,query,top)
        if not hits: st.warning("No overlapping vocabulary. Try a different query or Transformer embeddings.")
        for i,score in hits:
            st.markdown(f"**Document {i} · Cosine similarity {score:.3f}**")
            st.write(frame.text.iloc[i][:1500]); st.divider()
with bench:
    st.caption("K-Means on original embeddings versus projection coordinates, same corpus and seed. Optional model downloads may be required.")
    methods = st.multiselect("Representations",["TF-IDF","Transformer"],default=["TF-IDF"])
    projections = st.multiselect("Projections",["SVD","PCA","t-SNE","UMAP"],default=["SVD","PCA"])
    bk = st.slider("Benchmark clusters",2,min(15,len(frame)-1),min(5,len(frame)-1))
    bkey = (config,tuple(methods),tuple(projections),bk)
    if st.button("Run benchmark",disabled=not(methods and projections)):
        try:
            with st.spinner("Running benchmark..."):
                result = run_benchmark(frame,methods,projections,bk,seed)
                st.session_state["benchmark"] = (bkey,result)
        except Exception as exc: st.error(str(exc))
    if "benchmark" in st.session_state and st.session_state["benchmark"][0]==bkey:
        result=st.session_state["benchmark"][1]
        st.dataframe(result,use_container_width=True)
        st.download_button("Download benchmark CSV",result.to_csv(index=False),"benchmark.csv","text/csv")
with docs:
    out=frame.assign(cluster=groups,x=coords[:,0],y=coords[:,1])
    if dims == 3: out["z"]=coords[:,2]
    st.dataframe(out,use_container_width=True)
    st.download_button("Download analysis CSV",out.to_csv(index=False),"embedscope_analysis.csv","text/csv")
