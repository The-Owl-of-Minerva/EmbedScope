"""Run from repository root: python -m experiments.run_benchmark --dataset python-docs"""
import argparse
import json
import platform
from pathlib import Path
import sklearn
from embedscope.datasets import load_demo, load_python_docs, load_newsgroups
from embedscope.benchmark import run_benchmark
from embedscope.embeddings import EMBEDDINGS
from embedscope.reduction import PROJECTIONS
from embedscope.clustering import CLUSTERINGS, DENSITY_METHODS

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['demo','python-docs','newsgroups'],default='python-docs')
    parser.add_argument('--limit',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--embeddings',nargs='+',choices=EMBEDDINGS,default=['TF-IDF'])
    parser.add_argument('--projections',nargs='+',choices=PROJECTIONS,default=['SVD','PCA'])
    parser.add_argument('--algorithm',choices=[m for m in CLUSTERINGS if m not in DENSITY_METHODS],default='K-Means')
    parser.add_argument('--clusters',type=int,default=5)
    parser.add_argument('--output',type=Path,default=Path('results/benchmark.csv'))
    args=parser.parse_args()
    frame=load_demo() if args.dataset=='demo' else (load_python_docs(args.limit,args.seed) if args.dataset=='python-docs' else load_newsgroups(args.limit,args.seed))
    result=run_benchmark(frame,args.embeddings,args.projections,args.clusters,args.seed,args.algorithm)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.output,index=False)
    meta={'dataset':args.dataset,'documents':len(frame),'python':platform.python_version(),'scikit_learn':sklearn.__version__,'seed':args.seed,'clusters':args.clusters,'algorithm':args.algorithm,'embeddings':args.embeddings,'projections':args.projections}
    args.output.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print(result.to_string(index=False)); print(f'Wrote {args.output}')
if __name__=='__main__': main()
