"""EmbedScope: interactive text representation and unsupervised learning workbench."""
import json
from time import perf_counter
import importlib.util
import pandas as pd
import plotly.express as px
import streamlit as st
from embedscope.datasets import load_demo, load_newsgroups, load_python_docs, clean_frame
from embedscope.embeddings import TextEmbedder, CORE_EMBEDDINGS
from embedscope.reduction import project, CORE_PROJECTIONS
from embedscope.clustering import cluster, CLUSTERINGS, DENSITY_METHODS
from embedscope.retrieval import retrieve, RETRIEVAL_METHODS
from embedscope.metrics import evaluate, projection_quality
from embedscope.visualization import scatter
from embedscope.benchmark import run_benchmark
from embedscope.insights import cluster_profiles, interpret

st.set_page_config(page_title='EmbedScope | Representation Learning', page_icon='🔎', layout='wide')
st.markdown('''<style>
.block-container{padding-top:2.2rem;max-width:1500px}
.es-hero{background:linear-gradient(112deg,#101e36,#164d63);color:#fff;padding:2rem 2.2rem;border-radius:16px;margin-bottom:1.2rem}
.es-hero h1{font-size:2.65rem;margin:0;color:white;letter-spacing:-.04em}
.es-hero p{color:#dcebf1;margin:.5rem 0 0;max-width:850px;font-size:1rem}
.es-kicker{font-size:.73rem;letter-spacing:.18em;color:#99e6db;font-weight:700}
[data-testid="stMetric"]{border:1px solid #8596a333;border-radius:12px;padding:12px 14px}
</style><div class="es-hero"><div class="es-kicker">EMBEDSCOPE / RESEARCH WORKBENCH</div><h1>Explore the geometry of text.</h1><p>Compare representations, discover semantic structure and measure what is preserved when high-dimensional data is projected into two or three dimensions.</p></div>''', unsafe_allow_html=True)
st.sidebar.title('EmbedScope')
st.sidebar.caption('01 / DATA · 02 / METHODS · 03 / RUN')

@st.cache_data(show_spinner=False)
def newsgroups(n,s):
    return load_newsgroups(n,s)

st.sidebar.header('01 · Dataset')
source = st.sidebar.selectbox('Source',['Python documentation (real, offline)','Offline demo (synthetic)','20 Newsgroups (download)','Upload CSV'])
limit = st.sidebar.slider('Maximum documents',100,2000,800,100)
seed = st.sidebar.number_input('Random seed',0,100000,42)
try:
    if source.startswith('Python'):
        frame=load_python_docs(limit,seed); note='Real standard-library docstrings. Module membership is a weak reference label; the corpus varies by Python version.'
    elif source.startswith('Offline'):
        frame=load_demo(); note='Synthetic topic-specific text for demonstrations; not a real-world benchmark.'
    elif source.startswith('20'):
        if not st.sidebar.checkbox('Download / load real dataset'):
            st.info('Enable the download in the sidebar to load 20 Newsgroups.'); st.stop()
        with st.spinner('Loading corpus...'):
            frame=newsgroups(limit,seed)
        note='Five selected newsgroup categories; headers, footers and quotes are removed heuristically.'
    else:
        uploaded=st.sidebar.file_uploader('CSV file',type='csv')
        if uploaded is None:
            st.info('Upload a CSV with a text column and optional reference labels. Avoid confidential documents.'); st.stop()
        raw=pd.read_csv(uploaded)
        text_col=st.sidebar.selectbox('Text column',list(raw.columns))
        labels=st.sidebar.selectbox('Optional reference labels',[None]+[x for x in raw.columns if x!=text_col])
        frame=clean_frame(raw,text_col,labels,limit,seed); note='Uploaded data: empty and duplicate texts are removed before sampling.'
except Exception as exc:
    st.error(f'Cannot load data: {exc}'); st.stop()
if len(frame)<5:
    st.error('At least five unique nonempty documents are required.'); st.stop()

st.sidebar.header('02 · Methods')
emb_options=list(CORE_EMBEDDINGS)+(['Transformer'] if importlib.util.find_spec('sentence_transformers') else [])
proj_options=list(CORE_PROJECTIONS)+(['UMAP'] if importlib.util.find_spec('umap') else [])
embedding=st.sidebar.selectbox('Representation',emb_options,help='Compare lexical counts, weighted n-grams, hashing, latent semantics and optional pretrained embeddings.')
projection=st.sidebar.selectbox('Projection',proj_options)
dims=st.sidebar.radio('Display dimensions',[2,3],horizontal=True)
algorithm=st.sidebar.selectbox('Clustering',CLUSTERINGS)
k=st.sidebar.slider('Clusters',2,min(15,len(frame)-1),min(5,len(frame)-1)) if algorithm not in DENSITY_METHODS else 5
eps=st.sidebar.slider('DBSCAN cosine radius',0.05,1.0,0.35,0.05) if algorithm=='DBSCAN' else 0.35
min_samples=st.sidebar.slider('Density minimum samples',2,min(15,len(frame)),5) if algorithm in DENSITY_METHODS else 5
space=st.sidebar.radio('Clustering space',['Original representation','Projected coordinates'])
if 'Transformer' not in emb_options or 'UMAP' not in proj_options:
    st.sidebar.caption('Optional methods are enabled when the corresponding packages are installed (requirements-full.txt).')
st.sidebar.header('03 · Run')
run=st.sidebar.button('Run analysis',type='primary',use_container_width=True)
config=(source,seed,embedding,projection,dims,algorithm,k,eps,min_samples,space,tuple(pd.util.hash_pandas_object(frame,index=False)))

# A first-class landing page, with real corpus statistics before any model is fitted.
lengths=frame.text.str.split().str.len()
cols=st.columns(4)
cols[0].metric('Documents',f'{len(frame):,}')
cols[1].metric('Reference categories',frame.label.nunique() if 'label' in frame else 'Not provided')
cols[2].metric('Median words',f'{lengths.median():.0f}')
cols[3].metric('Selected method',embedding)
st.caption(note)
left,right=st.columns([2,1])
with left:
    st.markdown('**Workflow**  ·  Corpus → Representation → Projection / Clustering → Evaluation')
with right:
    quick=st.button('Run selected experiment',type='primary',use_container_width=True)
if run or quick:
    st.session_state.pop('analysis',None)
    try:
        with st.spinner('Fitting representations, projection and clusters...'):
            start=perf_counter(); encoder=TextEmbedder(embedding, seed=seed); matrix=encoder.fit_transform(frame.text); coords=project(matrix,projection,dims,seed)
            target=matrix if space=='Original representation' else coords
            groups=cluster(target,algorithm,k,eps,min_samples,seed)
            scores=evaluate(target,groups,frame.label if 'label' in frame else None,seed)
            quality=projection_quality(matrix,coords,seed)
            profiles=cluster_profiles(frame,groups)
        st.session_state['analysis']=(config,encoder,matrix,coords,groups,scores,quality,profiles,perf_counter()-start)
    except Exception as exc:
        st.error(f'Analysis failed: {exc}')
ready='analysis' in st.session_state and st.session_state['analysis'][0]==config
if not ready:
    st.info('Configure the experiment and click Run selected experiment. The default offline TF-IDF / SVD workflow needs no model download.')

# Keep all navigation accessible, even before fitting a model.
overview,explore,search,bench,docs,guide=st.tabs(['Overview','Embedding explorer','Semantic search','Benchmark','Data & exports','Method guide'])
with overview:
    st.subheader('Corpus at a glance')
    a,b=st.columns(2)
    with a:
        if 'label' in frame:
            counts=frame.label.value_counts().rename_axis('category').reset_index(name='documents')
            st.plotly_chart(px.bar(counts,x='documents',y='category',orientation='h',title='Reference category distribution',color_discrete_sequence=['#187d87']).update_layout(yaxis={'categoryorder':'total ascending'},margin=dict(l=10,r=10,t=50,b=10)),use_container_width=True)
        else:
            st.info('Reference category distribution is unavailable for unlabeled data.')
    with b:
        st.plotly_chart(px.histogram(pd.DataFrame({'Words':lengths}),x='Words',nbins=20,title='Document length distribution',color_discrete_sequence=['#187d87']).update_layout(margin=dict(l=10,r=10,t=50,b=10)),use_container_width=True)
    st.subheader('Research questions')
    st.markdown('''**Representation:** How do lexical and semantic embeddings differ?\n\n**Geometry:** How much neighborhood structure survives dimensionality reduction?\n\n**Clustering:** Does projecting before clustering change agreement with reference labels?''')
    if ready:
        st.success('Experiment complete. Open Embedding explorer for the fitted results.')
    with st.expander('Preview source documents',expanded=False):
        st.dataframe(frame.head(10),use_container_width=True)
with explore:
    if not ready:
        st.info('Run the selected experiment to unlock the embedding explorer.')
    else:
        _,encoder,matrix,coords,groups,scores,quality,profiles,elapsed=st.session_state['analysis']
        st.subheader('Representation geometry')
        st.caption(f'{embedding} · {projection} {dims}D · {algorithm} · {space} · seed {seed}')
        mcols=st.columns(5)
        for col,(name,val) in zip(mcols,[('Features',matrix.shape[1]),('Clusters',scores['clusters']),('Trustworthiness',quality),('ARI',scores['ari']),('NMI',scores['nmi'])]):
            col.metric(name,'N/A' if val is None else (f'{val:.3f}' if isinstance(val,float) else val))
        color_by=st.radio('Color points by',['cluster']+(['label'] if 'label' in frame else []),horizontal=True)
        fig=scatter(frame,coords,groups,color_by)
        st.plotly_chart(fig,use_container_width=True)
        a,b,c=st.columns(3)
        a.metric('Cosine silhouette','N/A' if scores['silhouette'] is None else f"{scores['silhouette']:.3f}")
        b.metric('Noise fraction',f"{scores['noise_fraction']:.1%}")
        c.metric('Analysis runtime',f'{elapsed:.2f} s')
        st.subheader('Experimental insights')
        for line in interpret(scores,quality): st.write(line)
        st.caption('Descriptive in-sample findings, not evidence of out-of-sample predictive performance. Labels are used only for evaluation; Density-clustering noise is excluded from silhouette but included in ARI/NMI.')
        st.subheader('Cluster profiles')
        a,b=st.columns([1,2])
        with a:
            st.plotly_chart(px.bar(profiles,x='cluster',y='documents',color='cluster',title='Cluster sizes').update_layout(showlegend=False,margin=dict(l=10,r=10,t=50,b=10)),use_container_width=True)
        with b:
            st.dataframe(profiles,use_container_width=True,hide_index=True)
            st.caption('Keywords are descriptive mean TF-IDF terms computed after clustering, not learned topic labels.')
        if 'label' in frame:
            ct=pd.crosstab(frame.label, pd.Series(groups,name='cluster').map(lambda g:'Noise' if g==-1 else f'Cluster {g}'))
            st.plotly_chart(px.imshow(ct,aspect='auto',labels={'x':'Predicted cluster','y':'Reference category','color':'Documents'},color_continuous_scale='Teal',title='Reference category × cluster').update_layout(margin=dict(l=10,r=10,t=50,b=10)),use_container_width=True)
with search:
    st.subheader('Retrieve related documents')
    st.caption('Exact ranking in the original fitted representation. Distance scores use 1/(1 + distance); scores are not relevance probabilities.')
    if not ready:
        st.info('Run an analysis to fit the retrieval index.')
    else:
        query=st.text_input('Search query',placeholder='e.g. probability distribution, mean, or file paths')
        similarity=st.selectbox('Similarity / distance',RETRIEVAL_METHODS)
        top=st.slider('Results',1,min(20,len(frame)),min(5,len(frame)))
        if query.strip():
            try:
                hits=retrieve(encoder,matrix,query,top,similarity)
                if not hits: st.warning('The query has a zero representation. Try a different query or representation.')
                for rank,(i,score) in enumerate(hits,1):
                    with st.expander(f'{rank:02d} · Document {i} · {similarity} score {score:.3f}',expanded=rank==1):
                        if 'label' in frame: st.caption(f'Reference: {frame.label.iloc[i]}')
                        st.write(frame.text.iloc[i])
            except Exception as exc: st.error(f'Retrieval failed: {exc}')
with bench:
    st.subheader('Controlled comparison')
    st.caption('Independent benchmark: compare a fixed-count clustering method in original embeddings versus 2D projections, on the same corpus and seed. No prior analysis is required.')
    a,b,c=st.columns(3)
    with a: methods=st.multiselect('Representations',emb_options,default=['TF-IDF'])
    with b: projections=st.multiselect('Projections',proj_options,default=['SVD','PCA'])
    with c:
        bk=st.slider('Benchmark clusters',2,min(15,len(frame)-1),min(5,len(frame)-1))
        bm=st.selectbox('Benchmark clustering',[m for m in CLUSTERINGS if m not in DENSITY_METHODS])
    bkey=(config[0],config[1],config[-1],tuple(methods),tuple(projections),bk,bm)
    if st.button('Run benchmark',type='primary',disabled=not(methods and projections)):
        st.session_state.pop('benchmark',None)
        try:
            with st.spinner('Running benchmark...'):
                result=run_benchmark(frame,methods,projections,bk,seed,bm)
                st.session_state['benchmark']=(bkey,result)
        except Exception as exc: st.error(f'Benchmark failed: {exc}')
    if 'benchmark' in st.session_state and st.session_state['benchmark'][0]==bkey:
        result=st.session_state['benchmark'][1]
        chart=result.assign(experiment=result.embedding+' / '+result.projection)
        if result.ari.notna().any():
            metric=st.radio('Partition agreement',['ARI','NMI'],horizontal=True)
            col=metric.lower(); long=chart.melt(id_vars='experiment',value_vars=[col,'projected_'+col],var_name='space',value_name=metric)
            long['space']=long.space.map({col:'Original','projected_'+col:'Projected'})
            st.plotly_chart(px.bar(long,x='experiment',y=metric,color='space',barmode='group',title='Original vs. projected partition agreement'),use_container_width=True)
            delta=result['projected_'+col]-result[col]
            st.write(f'Across {len(result)} configurations, projected-minus-original {metric} ranged from {delta.min():+.3f} to {delta.max():+.3f}. This is an exploratory comparison on one corpus and seed.')
        st.plotly_chart(px.bar(chart,x='experiment',y='trustworthiness',title='Local neighborhood preservation').update_yaxes(range=[0,1]),use_container_width=True)
        st.dataframe(result,use_container_width=True,hide_index=True)
        st.download_button('Download benchmark CSV',result.to_csv(index=False),'benchmark.csv','text/csv')
with docs:
    st.subheader('Inspect and export')
    out=frame.copy()
    if ready:
        out=out.assign(cluster=groups,x=coords[:,0],y=coords[:,1])
        if dims==3: out['z']=coords[:,2]
        st.download_button('Download analysis CSV',out.to_csv(index=False),'embedscope_analysis.csv','text/csv')
        metadata={'source':source,'documents':len(frame),'seed':seed,'representation':embedding,'projection':projection,'display_dimensions':dims,'algorithm':algorithm,'clusters_requested':k if algorithm not in DENSITY_METHODS else None,'dbscan_eps':eps if algorithm=='DBSCAN' else None,'density_min_samples':min_samples if algorithm in DENSITY_METHODS else None,'clustering_space':space,'metrics':scores,'trustworthiness':quality,'runtime_seconds':elapsed}
        st.download_button('Download experiment metadata (JSON)',json.dumps(metadata,indent=2),'experiment.json','application/json')
        st.download_button('Download interactive plot (HTML)',scatter(frame,coords,groups).to_html(include_plotlyjs=True),'embedding.html','text/html')
        st.download_button('Download cluster profiles',profiles.to_csv(index=False),'cluster_profiles.csv','text/csv')
    else:
        st.download_button('Download corpus CSV',out.to_csv(index=False),'corpus.csv','text/csv')
    st.dataframe(out,use_container_width=True)
with guide:
    st.subheader('Methods and interpretation')
    st.markdown('**TF-IDF / Character TF-IDF** — weighted word or character n-grams. **Bag of Words / Binary BoW** — counts or presence. **Hashing** — fixed-size hashed features with possible collisions. **LSA** — truncated SVD of TF-IDF. **Transformer** — pretrained dense semantic vectors.')
    st.latex(r'\mathrm{tfidf}(t,d)=\mathrm{tf}(t,d)\,\mathrm{idf}(t)')
    st.markdown('**SVD / PCA** — linear projections. **Random projection** — Gaussian linear baseline. **ICA** — independent components. **t-SNE / UMAP / Isomap / Spectral embedding** — nonlinear geometry and neighborhood methods. A visually distinct cluster is not proof of semantic separation.')
    st.latex(r'\min_{\mu_1,\ldots,\mu_K}\sum_i\min_k\|x_i-\mu_k\|_2^2')
    st.markdown('**K-Means / Mini-batch K-Means** — normalized centroid partitioning. **GMM** — diagonal-covariance mixture on compact features. **Ward / average linkage** — hierarchical grouping on compact Euclidean features or original cosine distances. **BIRCH / Spectral** — compact-feature clustering via a feature tree (radius scaled to corpus spread) or neighbor graph. A disconnected graph or too few BIRCH subclusters can affect the result. **DBSCAN / OPTICS** — cosine density grouping; OPTICS extracts clusters with xi=0.05.')
    st.markdown('**ARI / NMI:** agreement with reference labels. **Silhouette:** cohesion and separation in the evaluated geometry. **Trustworthiness:** preservation of local neighborhoods. None is a substitute for independent retrieval relevance or downstream validation.')
    st.markdown('**Retrieval:** cosine and dot product rank larger scores first; Euclidean and Manhattan use inverse-distance scores. Hash collisions can produce incidental matches. Scores are not comparable across methods.')
    st.info('Results depend on the corpus, seed, geometry and hyperparameters. Repeat experiments across datasets and seeds before making general claims.')
st.caption('EmbedScope · v1.2 · Reproducible exploratory machine learning')
