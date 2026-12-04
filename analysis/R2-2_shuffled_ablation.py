# -*- coding: utf-8 -*-
"""
R2-2 (parts 2 & 3): shuffled-expression sensitivity + component ablation.
These require re-running training with modified inputs / disabled components,
so they are provided as skeletons with the exact steps and hooks to edit in
PyGeoNet-main/utils/model/edge_tool.py and PyGeoNet-main/model.py.

Run order:
  1) shuffled sensitivity  (section A)
  2) ablation              (section B)
"""

# ============================================================================
# A. Shuffled-expression sensitivity
#    Goal: show the model degrades when the biological signal is destroyed.
# ============================================================================
#
# Step 1 -- shuffle the MIL feature matrices (gene-wise permutation per file):
import os
import numpy as np
import pandas as pd


def shuffle_feature_dir(src_dir, dst_dir, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(dst_dir, exist_ok=True)
    for f in sorted(os.listdir(src_dir)):
        fp = os.path.join(src_dir, f)
        df = pd.read_csv(fp, sep='\t', header=0, index_col=0)
        vals = df.values.copy()
        for c in range(vals.shape[1]):          # permute each MIL feature column
            rng.shuffle(vals[:, c])
        out = pd.DataFrame(vals, index=df.index, columns=df.columns)
        out.to_csv(os.path.join(dst_dir, f), sep='\t')


# Step 2 -- re-run EO-GNN on the shuffled features:
#   python PyGeoNet-main/retrain_6d.py --cohort GEO --variant mil \
#       --feature_dir <shuffled_dir> ... (reuse the existing CLI)
#
# Step 3 -- evaluate with eval_outputs.py and compare Purity Rate / known_pct
#   against the un-shuffled run. If the metrics collapse toward the random
#   baseline, the model is learning real signal rather than noise.

# ============================================================================
# B. Component ablation
#    Goal: separate GNN propagation vs edge filtering vs edge completion.
# ============================================================================
#
# The three components live in edge_tool.py:
#   - GNN propagation   : `train_model(...)` (forward + centroid-cosine loss)
#   - edge filtering    : `filter_edges(...)`  (w1=0.6, w2=0.4)
#   - edge completion   : `add_edge(...)`      (w1=0.4, w2=0.6)
#
# Ablation arms (run each and report Purity Rate + curated match rate):
#   (1) full EO-GNN                    : propagation + filter + complete  (baseline)
#   (2) no filtering                   : propagation + complete only
#   (3) no completion                  : propagation + filter only
#   (4) no edge optimization           : propagation only (fixed graph)
#   (5) no propagation (static graph)  : filter + complete on the Spearman graph
#
# To implement: add a flag (e.g. --ablate {full,nofilter,nocomplete,noopt,noprop})
# to model_geo()/edge_pre() in edge_tool.py / model.py that skips the
# corresponding module call, then re-run retrain_6d.py / model.py per arm.

if __name__ == '__main__':
    print(__doc__)
    print('This file is a plan/skeleton; run the concrete steps above with the '
          'existing PyGeoNet-main CLI (retrain_6d.py / model.py / eval_outputs.py).')
