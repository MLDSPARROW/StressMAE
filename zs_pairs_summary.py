#!/usr/bin/env python3
"""Summary of the 17 dataset-to-dataset zero-shot comparisons of Section 5.4 (rules: results/zs/prereg_pairs.txt and
results/zs/prereg_pairs_repair.txt, results/zs/prereg_pairs_new.txt). Reads results/zs/pairs/*.json, writes results/zs/summary_pairs.txt.
The four AffectiveROAD pairs use the corrected runs (*_left.json, left wrist, whole recording, as in the published thesis);
the first runs (right wrist, drive only) are kept in the same folder but are not used.
  python zs_pairs_summary.py"""
import json

# file, paper, published value, score, averaging (as reported by the paper)
PAIRS = [
    ("W_to_SP_60", "TimePatch-SSL", 0.864, "auroc", "all_windows"),
    ("W_to_SP_30", "TimePatch-SSL", 0.732, "auroc", "all_windows"),
    ("SP_to_W_60", "TimePatch-SSL", 0.944, "auroc", "all_windows"),
    ("SP_to_W_30", "TimePatch-SSL", 0.829, "auroc", "all_windows"),
    ("W_to_SP_Kwon", "Kwon et al.", 0.564, "auroc", "all_windows"),
    ("SP_to_W_Kwon", "Kwon et al.", 0.897, "auroc", "all_windows"),
    ("W_to_C", "Calza-Metre and Borzi", 0.768, "macro_f1", "mean_per_person"),
    ("C_to_W", "Calza-Metre and Borzi", 0.719, "macro_f1", "mean_per_person"),
    ("W_to_A_left", "Calza-Metre and Borzi", 0.591, "macro_f1", "mean_per_person"),
    ("C_to_A_left", "Calza-Metre and Borzi", 0.668, "macro_f1", "mean_per_person"),
    ("A_to_W_left", "Calza-Metre and Borzi", 0.459, "macro_f1", "mean_per_person"),
    ("A_to_C_left", "Calza-Metre and Borzi", 0.604, "macro_f1", "mean_per_person"),
    ("W_to_E", "Behradfar et al.", 0.760, "auroc", "all_windows"),
    ("W_to_S", "Prajod and Andre 2022", 0.535, "macro_f1", "mean_per_person"),
    ("W_to_S_15", "Badici", 0.518, "auroc", "mean_per_person"),
    ("S_to_W", "Prajod and Andre 2022", 0.581, "macro_f1", "mean_per_person"),
    ("N_to_W_Abu", "Abu Owida et al.", 0.923, "auroc", "mean_per_person"),   # added 18 Dec 2026, rule prereg_pairs_new.txt
]
NAMES = {"N": "PhysioNet (Hongn)", "W": "WESAD", "SP": "Stress-Predict", "C": "Campanella", "A": "AffectiveROAD", "E": "exam", "S": "SWELL-KW"}
rows, higher = [], 0
for f, paper, pub, score, avg in PAIRS:
    d = json.load(open(f"results/zs/pairs/{f}.json"))
    ours = d["scores"]["StressMAE (main)"][avg][score]
    a, b = f.replace("_left", "").split("_to_"); b = b.split("_")[0]
    rows.append(f"{NAMES[a] + ' -> ' + NAMES[b]:32s} {d['pair']:10s} {paper:24s} {score:8s} {avg:16s} {pub:6.3f}  {ours:6.3f}  {'higher' if ours > pub else 'lower'}")
    higher += ours > pub
head = f"{'pair':32s} {'file tag':10s} {'published study':24s} {'score':8s} {'averaging':16s} {'paper':>6s}  {'ours':>6s}"
out = "\n".join([head, *rows, f"\nStressMAE higher than the published value in {higher} of {len(PAIRS)} comparisons."])
open("results/zs/summary_pairs.txt", "w").write(out + "\n"); print(out)
