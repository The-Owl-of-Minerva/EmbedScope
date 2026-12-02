# EmbedScope

![Version](https://img.shields.io/badge/version-1.1.0-187d87) ![Python](https://img.shields.io/badge/python-3.10–3.13-306998) ![License](https://img.shields.io/badge/license-MIT-187d87)

**Interactive Representation Learning and Semantic Data Analysis Workbench**

EmbedScope is a Python workbench for exploring the geometry of text representations, comparing dimensionality reduction methods, evaluating unsupervised clustering, and retrieving semantically related documents. Its goal is to make representation-learning experiments accessible, reproducible, and inspectable rather than treating a visually appealing two-dimensional projection as evidence of meaningful clusters.

## What you can explore

| Workspace | Purpose |
|---|---|
| **Overview** | Inspect actual corpus size, reference categories, document length distribution, and source text. |
| **Embedding explorer** | Explore 2D/3D projections, color by cluster or reference label, inspect cluster sizes, descriptive keywords and a reference-by-cluster heatmap. |
| **Semantic search** | Rank documents using exact cosine similarity on the fitted original representation. |
| **Benchmark** | Compare representations and projection methods with grouped agreement charts and neighborhood preservation scores. |
| **Data & exports** | Export assignments, coordinates, experiment metadata, cluster profiles and a standalone interactive HTML plot. |
| **Method guide** | Review mathematical objectives, evaluation metrics, and limitations. |

The browser interface is organized around a research workflow rather than a collection of isolated algorithms. A default offline experiment can be launched directly from the landing page. Optional methods appear when their dependencies are installed.

```mermaid
flowchart LR
    A[Text corpus] --> B[TF-IDF or Transformer]
    B --> C[2D or 3D projection]
    B --> D[Clustering in original space]
    C --> E[Clustering in projected space]
    C --> F[Interactive geometry]
    D --> G[Evaluation and profiles]
    E --> G
    B --> H[Cosine retrieval]
```

## Research questions

1. How do lexical TF-IDF and pretrained Transformer embeddings differ in their representation of documents?
2. Does a low-dimensional projection preserve local neighborhoods and cluster structure?
3. What trade-offs arise between clustering quality, representation dimension, and computational cost?

## Quick start (Windows PowerShell)

Python 3.11 or 3.12 is recommended. Run these commands from the extracted `EmbedScope` directory.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The default dataset is generated from real Python standard-library docstrings and requires no external model or dataset download. Select a representation, projection and clustering method in the sidebar, then click **Run analysis** in the sidebar or **Run selected experiment** on the landing page. Open **Embedding explorer** for the resulting plot and metrics. The **Benchmark** tab can run independently of the main experiment.

For the full feature set, install the optional Transformer and UMAP dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-full.txt
```

The Transformer uses a pretrained `sentence-transformers/all-MiniLM-L6-v2` model, downloaded on first use. CPU execution is supported; no GPU is required. Model download and the optional 20 Newsgroups corpus require Internet access. For Linux/macOS, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

## Features

| Component | Implementation |
|---|---|
| Data ingestion | Standard-library docstrings, synthetic demo, 20 Newsgroups, user CSV |
| Text representations | TF-IDF (unigrams/bigrams), pretrained Sentence Transformer (optional) |
| Projections | Truncated SVD, PCA, t-SNE, UMAP (optional); 2D or 3D |
| Clustering | K-Means, Gaussian mixture model, DBSCAN |
| Retrieval | Exact cosine similarity on original representations |
| Evaluation | ARI, NMI, cosine silhouette, noise fraction, projection trustworthiness |
| Interface | Streamlit and Plotly, corpus analytics, cluster profiles, comparison charts, method guide |
| Exports | Analysis CSV, benchmark CSV, cluster profiles CSV, experiment JSON, standalone interactive HTML |
| Reproducibility | Seeded experiments, benchmark CSV and metadata JSON, unit tests, CI configuration |

### Suggested first experiment

1. Select Python documentation, TF-IDF, SVD, two dimensions, K-Means and five clusters.
2. Run the experiment and compare cluster colors with reference-category colors.
3. Inspect the cluster profiles and reference-by-cluster heatmap.
4. Switch clustering space to projected coordinates and run again.
5. In Benchmark, compare SVD, PCA and t-SNE on the same corpus and seed. Use ARI/NMI to compare partitions and trustworthiness to inspect the projection separately.
6. Search for `probability distribution` or `file paths` in Semantic search. Export the analysis to inspect individual assignments.

The cluster keywords are mean TF-IDF terms computed after clustering, not supervised class names or learned topic labels. The interpretation panel reports descriptive results from the current run.

### Experimental design

Reference labels are not passed into representation fitting or clustering. They are used only for external evaluation. The default workflow clusters in the original embedding space and displays projected points separately. K-Means uses L2-normalized vectors; GMM uses a compact dense representation when needed; DBSCAN uses cosine distance. The benchmark compares K-Means on original and projected representations on the same corpus and random seed. ARI and NMI are useful for comparing partitions; silhouette scores computed in different geometries are not directly equivalent. Trustworthiness measures local neighborhood preservation and is not a measure of classification accuracy. DBSCAN noise is excluded from silhouette calculations but included as a label in ARI/NMI; the noise fraction is reported separately.

The current benchmark is an exploratory, in-sample unsupervised comparison, not an out-of-sample generalization study. A single seed is not sufficient for strong claims; future work should repeat experiments over seeds and datasets and evaluate retrieval on independently labeled relevance judgments.

## Reproduce experiments

```bash
python -m experiments.run_benchmark --dataset python-docs --projections SVD PCA t-SNE --output results/python_docs_baseline.csv
python -m experiments.run_benchmark --dataset newsgroups --limit 1000 --embeddings TF-IDF Transformer --projections SVD UMAP --output results/newsgroups_comparison.csv
python -m pytest -q
```

The second command requires the full optional dependencies and network access for initial downloads. On Windows, use the virtual environment Python path shown above if the environment is not activated.

### Included baseline results

![Recorded baseline comparison](assets/baseline_comparison.png)

These are actual results from an offline run on Python 3.13.5 and scikit-learn 1.8.0, using 72 public standard-library docstrings, TF-IDF (3,794 features), five K-Means clusters and seed 42. Module membership is a weak reference label, not a human-annotated semantic ground truth. The corpus may vary with the Python version.

| Projection | Original ARI | Projected ARI | Original NMI | Projected NMI | Trustworthiness |
|---|---:|---:|---:|---:|---:|
| SVD | 0.449 | 0.242 | 0.570 | 0.423 | 0.744 |
| PCA | 0.449 | 0.339 | 0.570 | 0.524 | 0.734 |
| t-SNE | 0.449 | 0.203 | 0.570 | 0.337 | 0.695 |

In this small baseline, clustering on the original TF-IDF representation achieved higher agreement with reference labels than clustering on any of the tested two-dimensional projections. This illustrates why projection quality and clustering quality should be evaluated separately. It does not establish a universal advantage of high-dimensional clustering or a ranking of projection methods.

See `results/python_docs_baseline.csv` and its metadata JSON for the full recorded measurements. The included interactive HTML plot is a real offline experiment output, not a UI screenshot or mockup.

## Repository layout

```text
embedscope/           # modular representation, clustering, metrics and retrieval code
  data/demo.csv       # clearly labeled synthetic example corpus
experiments/          # reproducible benchmark CLI
results/              # measured baseline results and interactive HTML plot
assets/               # visualization of recorded benchmark results
.streamlit/           # interface theme
tests/                # core algorithm and data tests
.github/workflows/    # GitHub Actions configuration
app.py                # Streamlit application
pyproject.toml        # package metadata and dependency extras
```

## Data and model notes

- Offline real corpus: Python standard library (`statistics`, `pathlib`, `datetime`, `itertools`, `re`, `json`) public docstrings, loaded locally from the installed interpreter; corpus varies by Python version. Python is separately licensed under the PSF license.
- Synthetic demo: generated topic-specific sentence templates; not a real-world benchmark.
- [20 Newsgroups](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset): five selected categories, loaded through scikit-learn with headers, footers and quotes removed where possible. The removal is heuristic. Dataset content is not bundled.
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): pretrained model; weights are downloaded separately and retain their original license. EmbedScope does not train this model from scratch.
- CSV upload: choose a text column and optional label column. Empty texts and exact duplicate texts are removed; long documents may be truncated by the Transformer tokenizer. Avoid uploading confidential data to a publicly hosted instance.

## Testing and deployment

```bash
python -m pytest -v
python -m pip check
python -m streamlit run app.py
```

The included baseline is a recorded offline TF-IDF experiment. Optional Transformer and UMAP results are not included in the baseline. To deploy the lightweight application on Streamlit Community Cloud, select the repository's `main` branch and `app.py` as the entry point. The default `requirements.txt` installs the offline functionality. For optional methods, install `requirements-full.txt` in an environment with sufficient memory and network access. Run the desired experiment to obtain its actual measurements.

## Version 1.1.0

- Redesigned landing page with live corpus statistics and an accessible experiment launcher.
- Added descriptive cluster profiles, reference-category heatmaps and numerical interpretation.
- Added benchmark comparison charts and a standalone benchmark workflow.
- Added experiment metadata, cluster profile and interactive HTML exports.
- Added a mathematical method guide and tests for cluster profiling.
- Optional neural and nonlinear methods are shown only when their packages are available.

## License

MIT for the project code; external datasets, pretrained models and Python documentation retain their respective terms.
