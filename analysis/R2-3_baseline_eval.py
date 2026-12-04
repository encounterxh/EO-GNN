# -*- coding: utf-8 -*-
"""
R2-3 (part 3): evaluate any network (EO-GNN / WGCNA / GENIE3) with the same
metrics at a matched edge count. Uses the SAME edge_metrics() as eval_outputs.py
so Purity Rate and curated-match rate are directly comparable.

Usage:
  python R2-3_baseline_eval.py \
    --edges result_edges.txt \
    --pathway PyGeoNet-main/model-data/pathway.xlsx \
    --known  PyGeoNet-main/model-data/contrast_gene.txt
"""
import argparse, os, sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath('PyGeoNet-main'))
from eval_outputs import load_pathways, load_known, edge_metrics  # noqa: E402


def load_edges(path):
    df = pd.read_csv(path, sep='\t', header=0)
    if 'GeneA' in df.columns and 'GeneB' in df.columns:
        return list(zip(df['GeneA'].astype(str), df['GeneB'].astype(str)))
    if 'geneA' in df.columns and 'geneB' in df.columns:
        return list(zip(df['geneA'].astype(str), df['geneB'].astype(str)))
    if 'regulator' in df.columns and 'target' in df.columns:
        return list(zip(df['regulator'].astype(str), df['target'].astype(str)))
    return list(zip(df.iloc[:, 0].astype(str), df.iloc[:, 1].astype(str)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--edges', required=True)
    ap.add_argument('--pathway', required=True)
    ap.add_argument('--known', required=True)
    args = ap.parse_args()

    pathways, mem = load_pathways(args.pathway)
    known = load_known(args.known)
    edges = load_edges(args.edges)
    print(f'loaded {len(edges)} edges, {len(pathways)} pathways, {len(known)} known pairs')

    rP, comemb, known_frac = edge_metrics(edges, pathways, mem, known)
    print(f'\n=== metrics for {args.edges} ===')
    print(f'edges                : {len(edges)}')
    print(f'Purity Rate (mean rP): {np.mean(rP):.6f}')
    print(f'pathway co-membership: {100 * comemb:.3f}%')
    print(f'curated match rate   : {100 * known_frac:.3f}%')


if __name__ == '__main__':
    main()
