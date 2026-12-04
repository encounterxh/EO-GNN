"""
Evaluate optimized gene-relationship networks (edge_pre outputs) and compare
feature-reduction variants (e.g. PCA-6 vs MIL-6).

For every result network (gene_new0.txt = optimized edges as GeneA,GeneB symbol
pairs) it computes:
  * Purity Rate (PR)            -- mean over the 33 curated pathways of
                                   r_P(after)/r_P(before), where r_P = fraction of
                                   edges with both endpoints inside pathway P
                                   (manuscript Eqs. 2-1..2-5). PR>1 = enrichment.
  * pathway co-membership %     -- fraction of optimized edges whose endpoints
                                   share at least one curated pathway.
  * known-interaction match %   -- fraction of optimized edges present in the
                                   curated interaction reference (contrast_gene).

The "before" network is the group's initial Spearman graph (gene.txt) mapped to
symbols, i.e. the raw-Spearman baseline (no GNN).

Layout expected (produced by retrain_6d.py with output tagging):
  input/<test>/GEO/<group>/results_<variant>/result_data_GCN_<thf>_<tha>_seed<seed>/gene_new0.txt

Usage
-----
python eval_outputs.py --input_root ../input --variants pca mil \
    --pathway model-data/pathway.xlsx --contrast model-data/contrast_gene.txt \
    --gene_list utils/model/gene_list.csv --out eval_table.csv
"""

import argparse
import glob
import os
import numpy as np
import pandas as pd


def load_pathways(path):
    pw = pd.read_excel(path, sheet_name='Sheet1', header=None).iloc[1:]
    sets = []
    for _, row in pw.iterrows():
        genes = set(str(x) for x in row.iloc[1:] if pd.notna(x) and str(x) != 'nan')
        if genes:
            sets.append(genes)
    mem = {}
    for i, P in enumerate(sets):
        for g in P:
            mem.setdefault(g, set()).add(i)
    return sets, mem


def load_known(path):
    cg = pd.read_csv(path, sep='\t')
    return set(frozenset((str(a), str(b))) for a, b in zip(cg.Gene1, cg.Gene2) if str(a) != str(b))


def edge_metrics(edges, pathways, mem, known):
    """edges: list of (symA, symB). Returns (PR-ingredients per pathway, comemb%, known%)."""
    tot = len(edges)
    if tot == 0:
        return None
    co = kn = 0
    pcount = np.zeros(len(pathways), dtype=float)
    for a, b in edges:
        ma, mb = mem.get(a), mem.get(b)
        if ma and mb:
            inter = ma & mb
            if inter:
                co += 1
                for p in inter:
                    pcount[p] += 1
        if frozenset((a, b)) in known:
            kn += 1
    return pcount / tot, co / tot, kn / tot  # r_P vector, comemb frac, known frac


def initial_edges_symbols(test, group, input_root, gene_list_df, cohort="GEO"):
    """Map the group's initial gene.txt (index pairs) to symbol pairs."""
    base = os.path.join(input_root, test, cohort, group)
    inv = {}
    for ln in open(os.path.join(base, "gene_map.txt"), encoding='utf-8'):
        k, v = ln.strip().split(':'); inv[int(v)] = k.strip()
    e2s = dict(zip(gene_list_df.iloc[:, 0].astype(str), gene_list_df.iloc[:, 1].astype(str)))
    d = pd.read_csv(os.path.join(base, "gene.txt"), sep='\t')
    edges = []
    for a, b in zip(d.iloc[:, 0].values, d.iloc[:, 1].values):
        sa, sb = e2s.get(inv.get(a, '')), e2s.get(inv.get(b, ''))
        if sa and sb:
            edges.append((sa, sb))
    return edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_root", default="../input")
    ap.add_argument("--variants", nargs="+", default=["pca", "mil"])
    ap.add_argument("--tests", nargs="+", default=["test1", "test2", "test3", "test4"])
    ap.add_argument("--groups", nargs="+", default=["normal", "cancer", "primary", "metastasis"])
    ap.add_argument("--pathway", default="model-data/pathway.xlsx")
    ap.add_argument("--cohorts", nargs="+", default=["GEO"], help="e.g. GEO TCGA")
    ap.add_argument("--contrast", default="model-data/contrast_gene.txt")
    ap.add_argument("--gene_list", default="utils/model/gene_list.csv")
    ap.add_argument("--out", default="eval_table.csv")
    args = ap.parse_args()

    pathways, mem = load_pathways(args.pathway)
    known = load_known(args.contrast)
    gl = pd.read_csv(args.gene_list)
    print(f"pathways={len(pathways)}  known_pairs={len(known)}")

    # cache "before" metrics per (cohort,test,group)
    before_cache = {}
    rows = []
    for cohort in args.cohorts:
        for variant in args.variants:
            for test in args.tests:
                for group in args.groups:
                    key = (cohort, test, group)
                    base = os.path.join(args.input_root, test, cohort, group)
                    if not os.path.isfile(os.path.join(base, "gene.txt")):
                        continue
                    if key not in before_cache:
                        be = initial_edges_symbols(test, group, args.input_root, gl, cohort)
                        before_cache[key] = edge_metrics(be, pathways, mem, known)
                    rP_before, co_b, kn_b = before_cache[key]

                    pat = os.path.join(base, f"results_{variant}", "result_data_*", "gene_new0.txt")
                    for f in sorted(glob.glob(pat)):
                        d = pd.read_csv(f, sep='\t')
                        edges = list(zip(d.iloc[:, 0].astype(str), d.iloc[:, 1].astype(str)))
                        m = edge_metrics(edges, pathways, mem, known)
                        if m is None:
                            continue
                        rP_after, co_a, kn_a = m
                        with np.errstate(divide='ignore', invalid='ignore'):
                            pr = rP_after / rP_before
                        pr = np.nanmean(pr[np.isfinite(pr)])
                        rows.append(dict(cohort=cohort, variant=variant, test=test, group=group,
                                     seed=os.path.basename(os.path.dirname(f)),
                                     n_edges=len(edges), purity_rate=round(pr, 4),
                                     comemb_pct=round(100 * co_a, 3), known_pct=round(100 * kn_a, 3),
                                     known_pct_before=round(100 * kn_b, 3)))

    if not rows:
        print("No result networks found. Run retrain_6d.py first (it writes results_<variant>/).")
        return
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nPer-run table -> {args.out}  ({len(df)} runs)")

    # aggregate: cohort x test, mean over groups & seeds
    agg = df.groupby(['cohort', 'variant', 'test']).agg(
        purity_rate=('purity_rate', 'mean'),
        known_pct=('known_pct', 'mean'),
        comemb_pct=('comemb_pct', 'mean')).round(3)
    print("\n=== mean by cohort x variant x test ===")
    print(agg.to_string())
    print("\n=== variant overall (mean over all runs) ===")
    print(df.groupby('variant')[['purity_rate', 'known_pct', 'comemb_pct']].mean().round(3).to_string())
    print(f"\nraw-Spearman baseline known%% (before, mean): {df['known_pct_before'].mean():.3f}")


if __name__ == "__main__":
    main()
