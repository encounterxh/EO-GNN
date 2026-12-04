"""
MIL-based node-feature reduction (drop-in alternative to per-dataset PCA).

Motivation
----------
The default pipeline reduces each dataset's expression matrix (genes x samples)
with an INDEPENDENT PCA per dataset. PCA components are defined only up to sign,
ordering and an arbitrary per-dataset basis, so "PC1" of dataset A and "PC1" of
dataset B are not the same axis. The multi-graph similarity loss therefore has to
spend capacity merely aligning incomparable bases, and PCA additionally requires
n_components <= n_samples, which forces the >=6-sample dataset filter.

We instead treat each gene as a BAG and its per-sample expression values as the
INSTANCES of that bag (Multiple Instance Learning). A permutation- and
count-invariant pooling of the instances yields a fixed-dimensional gene
embedding that lives in the SAME, directly comparable feature space across every
dataset, and is defined for any sample count (including < 6).

Two poolers are provided:
  * StatMIL  -- non-parametric Deep-Sets-style pooling (default, no training):
                [mean, std, min, median, max, IQR] per gene -> 6 dims.
  * AttentionMIL -- gated-attention MIL pooling (Ilse et al., 2018), learnable;
                provided as a module for joint/standalone training.

I/O matches standard.pca: reads a genes x samples matrix (tab-sep, first column
= gene id), writes a genes x d matrix (index 0..N-1, columns MIL1..MILd).
"""

import os
import glob
import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Non-parametric MIL pooling (Deep-Sets style; no training required)
# --------------------------------------------------------------------------- #
def stat_mil_pool(expr: np.ndarray) -> np.ndarray:
    """
    expr: (N_genes, N_samples) array. Each row = one gene's bag of sample
          instances. Returns (N_genes, 6) permutation/count-invariant features:
          [mean, std, min, median, max, IQR].
    """
    if expr.shape[1] == 0:
        return np.zeros((expr.shape[0], 6), dtype=float)
    mean = expr.mean(axis=1)
    std = expr.std(axis=1)
    mn = expr.min(axis=1)
    med = np.median(expr, axis=1)
    mx = expr.max(axis=1)
    q75, q25 = np.percentile(expr, [75, 25], axis=1)
    iqr = q75 - q25
    return np.column_stack([mean, std, mn, med, mx, iqr])


def zscore_columns(mat: np.ndarray) -> np.ndarray:
    """Per-feature z-score across genes so columns are on a comparable scale
    (mirrors the centred scale PCA produces; keeps the GCN input well-conditioned)."""
    mu = mat.mean(axis=0)
    sd = mat.std(axis=0)
    sd[sd == 0] = 1.0
    return (mat - mu) / sd


def reduce_file(input_file: str, output_file: str, standardize: bool = True) -> tuple:
    """Reduce one genes x samples file to genes x 6 MIL features."""
    df = pd.read_csv(input_file, sep='\t', index_col=0)
    df = df.astype(float).fillna(0.0)
    feats = stat_mil_pool(df.values)
    if standardize:
        feats = zscore_columns(feats)
    feats = np.round(feats, 4)
    out = pd.DataFrame(feats, columns=[f'MIL{i + 1}' for i in range(feats.shape[1])])
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    out.to_csv(output_file, sep='\t', index=True)
    return df.shape, out.shape


def reduce_dir(input_dir: str, output_dir: str, standardize: bool = True):
    """Batch-reduce every genes x samples file in input_dir."""
    files = sorted(glob.glob(os.path.join(input_dir, '*.txt')))
    res = []
    for f in files:
        s_in, s_out = reduce_file(f, os.path.join(output_dir, os.path.basename(f)), standardize)
        res.append((os.path.basename(f), s_in, s_out))
    return res


# --------------------------------------------------------------------------- #
# Learnable gated-attention MIL pooling (optional; needs a training objective,
# e.g. trained jointly with the GNN similarity loss). Instances are the scalar
# per-sample expressions embedded by a small MLP, then attention-pooled.
# --------------------------------------------------------------------------- #
try:
    import torch
    import torch.nn as nn

    class AttentionMIL(nn.Module):
        """Gated-attention MIL pooling (Ilse et al., 2018).

        Input  : list/tensor of bags; each bag = (N_samples, 1) scalar instances
                 for one gene (variable N_samples).
        Output : (out_dim,) gene embedding (permutation-invariant, count-invariant).
        """
        def __init__(self, inst_dim: int = 1, hidden: int = 32, out_dim: int = 6):
            super().__init__()
            self.phi = nn.Sequential(nn.Linear(inst_dim, hidden), nn.ELU(),
                                     nn.Linear(hidden, hidden), nn.ELU())
            self.att_V = nn.Linear(hidden, hidden)
            self.att_U = nn.Linear(hidden, hidden)
            self.att_w = nn.Linear(hidden, 1)
            self.head = nn.Linear(hidden, out_dim)

        def forward(self, bag):  # bag: (N_samples, inst_dim)
            h = self.phi(bag)                                  # (S, H)
            a = self.att_w(torch.tanh(self.att_V(h)) * torch.sigmoid(self.att_U(h)))  # (S,1)
            a = torch.softmax(a, dim=0)                        # attention over instances
            z = (a * h).sum(dim=0)                             # (H,) pooled bag
            return self.head(z)                                # (out_dim,)
except Exception:  # torch not available -> StatMIL still usable
    AttentionMIL = None


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description="MIL-based node-feature reduction (alternative to PCA).")
    p.add_argument('--input_dir', required=True, help="Directory of genes x samples matrices.")
    p.add_argument('--output_dir', required=True, help="Output directory for genes x 6 MIL features.")
    p.add_argument('--no_standardize', action='store_true', help="Disable per-feature z-scoring.")
    a = p.parse_args()
    r = reduce_dir(a.input_dir, a.output_dir, standardize=not a.no_standardize)
    for name, s_in, s_out in r:
        print(f'{name}: {s_in} -> {s_out}')
    print(f'Done. {len(r)} file(s) reduced to MIL features in {a.output_dir}')
