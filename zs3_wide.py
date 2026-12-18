#!/usr/bin/env python3
"""Two paths: simple body measures over 5-120 s (the same ones the baselines get) + the frozen pre-trained representation, one linear read-out.
  python zs3_wide.py <tag> [--threads 2]     alpha = weight of the representation (0 = logistic regression baseline). DEVELOPMENT people only, all runs logged."""
import argparse, time, os
import numpy as np, torch
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression
import zs, zs3
from run_experiments import SUBJECTS, SEED, set_seed


def simple(d, secs=(5, 30, 60, 120)):
    o = []
    for s in secs:
        k = max(1, round(s / 5))
        for c in range(3):
            v = d["X"][:, c]; m = v.mean(1); u = uniform_filter1d(m, k, mode="nearest"); q = uniform_filter1d((v ** 2).mean(1), k, mode="nearest")
            o += [u, np.sqrt(np.maximum(q - u ** 2, 0)), np.pad(m, (0, k), mode="edge")[k:] - np.pad(m, (k, 0), mode="edge")[:-k]]
    return zs.zs(np.stack(o, 1))


def pool(H, secs):
    return np.hstack([zs.zs(uniform_filter1d(H, max(1, round(s / 5)), axis=0, mode="nearest")) for s in secs])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--threads", type=int, default=2); a = ap.parse_args(); torch.set_num_threads(a.threads)
    D, T = zs3.load(SUBJECTS), zs3.load(zs.people("dev")); A = {**D, **T}; cfg = torch.load(f"{zs.RES}/sm2_{a.tag}.pt", weights_only=False)["cfg"]
    W = {k: simple(d) for k, d in A.items()}; k = {s: D[s]["y"] >= 0 for s in D}; y = np.concatenate([D[s]["y"][k[s]] for s in D])
    zs3.say(f"\n##### {time.strftime('%d %b %H:%M')} DEV people, two paths (simple measures + frozen representation of {a.tag}), linear read-out. AUROC / macro F1 / balanced accuracy")

    def go(n, X, C):
        f = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(np.concatenate([X[s][k[s]] for s in D]), y); zs3.row(n, {s: f.predict_proba(X[s])[:, 1] for s in T}, T)
    for tag in (a.tag, None):
        set_seed(SEED); m = zs3.get(tag, cfg); H = {s: zs3.embed(m, d) for s, d in A.items()}; nm = tag or "random"
        for secs in ((5,), (5, 60), (5, 30, 60, 120)):
            R = {s: pool(H[s], secs) / np.sqrt(len(secs)) for s in A}
            go(f"{nm} representation pooled {secs} C0.001", R, 0.001)
            for al in (0.1, 0.2, 0.4): go(f"{nm} two paths, pooled {secs} alpha{al} C0.01", {s: np.hstack([W[s], al * R[s]]) for s in A}, 0.01)
