"""
Retrain the GNN edge-optimization model on the 6-dimensional node features
(PCA-6 or MIL-6), for all four experimental configurations (test1-test4), all
phenotype groups, under multiple random seeds.

Each (test, group) is one multi-graph: edge_pre() loads the group's gene.txt as
the shared initial graph and every feature file in --feature_dir as one graph's
node-feature matrix (genes x 6). We run the same configuration twice -- once with
the PCA-6 features (expression_6pc) and once with the MIL features
(expression_mil) -- so the optimized networks can be compared downstream
(Purity Rate, pathway / known-interaction concordance).

Run on a GPU machine; on CPU the Spearman correlation matrices are slow.

Examples
--------
# dry-run: print all commands without executing
python retrain_6d.py --input_root ../input --variant pca --dry_run

# run PCA-6 retraining for every test/group with 5 seeds
python retrain_6d.py --input_root ../input --variant pca \
    --seeds 42 2024 2025 2026 3407

# run the MIL variant (uses expression_mil/)
python retrain_6d.py --input_root ../input --variant mil \
    --seeds 42 2024 2025 2026 3407
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys

GROUPS = ["normal", "cancer", "primary", "metastasis"]
TESTS = ["test1", "test2", "test3", "test4"]
VARIANT_DIR = {"pca": "expression_6pc", "mil": "expression_mil"}


def build_cmd(test, group, feat_subdir, conv_channels, th_filter, th_add, seeds, gene_map, gene_txt, feat_dir):
    cmd = [
        sys.executable, "model.py", "edge_pre",
        "--data_path", gene_txt,
        "--feature_dir", feat_dir,
        "--gene_map_path", gene_map,
        "--model_name", "GCN",
        "--conv_channels", *[str(c) for c in conv_channels],
        "--th_filter", str(th_filter),
        "--th_add", str(th_add),
        "--seeds", *[str(s) for s in seeds],
    ]
    return cmd


def main():
    ap = argparse.ArgumentParser(description="Retrain edge-optimization on 6-d features (PCA-6 / MIL).")
    ap.add_argument("--input_root", default="../input", help="Root containing test1..test4/GEO/<group>/")
    ap.add_argument("--variant", choices=["pca", "mil"], default="pca",
                    help="pca -> expression_6pc ; mil -> expression_mil")
    ap.add_argument("--cohort", default="GEO", choices=["GEO", "TCGA"],
                    help="GEO (base data) or TCGA (validation); TCGA exists only for test2/test4 and lacks metastasis")
    ap.add_argument("--tests", nargs="+", default=TESTS)
    ap.add_argument("--groups", nargs="+", default=GROUPS)
    ap.add_argument("--conv_channels", nargs="+", type=int, default=[8, 12, 9])
    ap.add_argument("--th_filter", type=float, default=0.1)
    ap.add_argument("--th_add", type=float, default=0.1)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 2024, 2025, 2026, 3407])
    ap.add_argument("--dry_run", action="store_true", help="Print commands, do not execute.")
    args = ap.parse_args()

    feat_subdir = VARIANT_DIR[args.variant]
    n_ok, n_skip, n_fail = 0, 0, 0

    for test in args.tests:
        for group in args.groups:
            base = os.path.join(args.input_root, test, args.cohort, group)
            feat_dir = os.path.join(base, feat_subdir)
            gene_txt = os.path.join(base, "gene.txt")
            gene_map = os.path.join(base, "gene_map.txt")

            if not (os.path.isdir(feat_dir) and os.path.isfile(gene_txt) and os.path.isfile(gene_map)):
                print(f"[SKIP] missing inputs for {test}/{group}  ({feat_dir})")
                n_skip += 1
                continue

            # RESUME: only run seeds whose optimized network (gene_new0.txt) is missing
            dest = os.path.join(base, f"results_{args.variant}")
            def done(seed):
                tag = f"result_data_GCN_{args.th_filter}_{args.th_add}_seed{seed}"
                return os.path.isfile(os.path.join(dest, tag, "gene_new0.txt"))
            missing = [s for s in args.seeds if not done(s)]
            if not missing:
                print(f"[SKIP-DONE] {test}/{group}  (all {len(args.seeds)} seeds present)")
                n_skip += 1
                continue

            print("=" * 90)
            print(f"[{args.variant.upper()}] {test}/{group}  (missing seeds={missing})")
            if args.dry_run:
                continue
            os.makedirs(dest, exist_ok=True)
            # Run ONE seed per subprocess so a crash in one seed never kills the others,
            # and move each seed's output as soon as it finishes.
            for seed in missing:
                cmd = build_cmd(test, group, feat_subdir, args.conv_channels,
                                args.th_filter, args.th_add, [seed], gene_map, gene_txt, feat_dir)
                print(f"  seed {seed}: " + " ".join(cmd))
                r = subprocess.run(cmd)
                moved = False
                for rd in glob.glob(os.path.join(base, "result_data_*")):
                    if os.path.isdir(rd) and os.path.isfile(os.path.join(rd, "gene_new0.txt")):
                        tgt = os.path.join(dest, os.path.basename(rd))
                        if os.path.exists(tgt):
                            shutil.rmtree(tgt)
                        shutil.move(rd, tgt)
                        moved = True
                if r.returncode == 0 and moved:
                    n_ok += 1
                else:
                    n_fail += 1
                    print(f"  [FAIL] {test}/{group} seed {seed} returncode={r.returncode}")

    print("=" * 90)
    print(f"variant={args.variant}  done: ok={n_ok}  skipped={n_skip}  failed={n_fail}")
    print("Outputs: input/<test>/GEO/<group>/result_data_GCN_<thf>_<tha>_seed<seed>/ "
          "(one folder per seed; contains optimized edges, loss.png, loss_num.txt).")


if __name__ == "__main__":
    main()
