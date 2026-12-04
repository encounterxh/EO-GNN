# -*- coding: utf-8 -*-
"""
R2-2 (part 1): representation-collapse diagnostics.
Load a trained GCN checkpoint, forward-pass each graph to obtain its flattened
graph representation z_k, and report:
  (a) pairwise cosine similarity of the z_k (if all ~1 -> collapse);
  (b) per-dimension variance of z_k (if ~0 -> collapse);
  (c) the training loss (1/|cos| average), as a reference.

Usage:
  python R2-2_embedding_diagnostics.py \
    --feature_dir input/test2/GEO/cancer/expression_mil \
    --edge_file  input/test2/GEO/cancer/<edge>.txt \
    --checkpoint input/test2/GEO/cancer/results_mil/result_data_GCN_0.2_0.2_seed42/model_first_phase_GCN_seed42.pth
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath('PyGeoNet-main'))
from utils.model.edge_tool import DynamicGCN  # noqa: E402

IN_CHANNELS = 6  # MIL-6 features
CONV_CHANNELS = [8, 12, 9]


def load_features(feature_dir):
    x = []
    names = []
    for root, dirs, files in os.walk(feature_dir):
        dirs.sort()
        for f in sorted(files):
            fp = os.path.join(root, f)
            df = pd.read_csv(fp, sep='\t', header=0, index_col=0).fillna(0)
            x.append(torch.tensor(df.values, dtype=torch.float))
            names.append(os.path.basename(fp))
    return x, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feature_dir', required=True)
    ap.add_argument('--edge_file', required=True)
    ap.add_argument('--checkpoint', required=True)
    args = ap.parse_args()

    x, names = load_features(args.feature_dir)
    print(f'loaded {len(x)} graphs from {args.feature_dir}')

    edge_index = pd.read_csv(args.edge_file, sep='\t', header=0).iloc[:, :2]
    edge_index = torch.tensor(edge_index.values, dtype=torch.long).t().contiguous()

    model = DynamicGCN([IN_CHANNELS] + CONV_CHANNELS)
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
    model.eval()

    zs = []
    with torch.no_grad():
        for xi in x:
            # DynamicGCN.forward adds self-loops internally; pass raw edge_index
            out = model(xi, edge_index)   # (n, out_channels)
            zs.append(out.flatten())      # graph-level vector z_k

    Z = torch.stack(zs)  # (K, D)
    K = Z.size(0)

    # (a) pairwise cosine similarity
    Z = F.normalize(Z, dim=1)
    sim = (Z @ Z.t()).numpy()
    off = sim[~np.eye(K, dtype=bool)]
    print('\n=== pairwise cosine similarity of graph representations z_k ===')
    print(f'mean={off.mean():.4f}  std={off.std():.4f}  min={off.min():.4f}  max={off.max():.4f}')
    print('(if mean ~ 1.0 and std ~ 0 -> representations collapsed to a single point)')

    # (b) per-dimension variance
    var = Z.var(dim=0).numpy()
    print('\n=== per-dimension variance of z_k ===')
    print(f'mean={var.mean():.6f}  min={var.min():.6f}  max={var.max():.6f}  n_zero={int((var < 1e-9).sum())}/{len(var)}')
    print('(if most dimensions have ~0 variance -> informative signal is lost)')

    # (c) reference loss (1/|cos| average)
    c = torch.mean(Z, dim=0)
    loss = torch.mean(1.0 / torch.abs(F.cosine_similarity(Z, c.unsqueeze(0), dim=1))).item()
    print(f'\n=== centroid-cosine loss 1/|cos| average = {loss:.4f} ===')


if __name__ == '__main__':
    main()
