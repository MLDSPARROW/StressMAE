#!/usr/bin/env python3
"""Dataset-to-dataset zero-shot tests on the same datasets, windows, labels and scores as the published papers (rule: results/zs/prereg_pairs.txt).
Recipe = the final zero-shot model, unchanged: three pre-trained encoders (p1, p2, p3; POPANE only, no labels) + one linear path, read-outs fitted on the SOURCE labels only.
  python zp_test.py run <pair> ...   each pair once (a finished pair is skipped)"""
import json, os, sys, time, warnings
import numpy as np, torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
import zp_labels as L, zs3, zs4
from zs3_wide import simple, pool
from run_experiments import set_seed
warnings.filterwarnings("ignore"); torch.set_num_threads(4); RES = "results/zs/pairs"; SECS = (5, 30, 60, 120); SIG = {"wesad": "wesadw", "sp": "stresspredict", "splog": "stresspredict", "campanella": "campanella", "affective": "affective", "swell": "swell", "exam": "exam"}
# pair: (source labels, source signals, target signals, test windows, score of the paper)
PAIRS = {"W>SP 60": ("wesad", "wesadw", "stresspredict", "sp60"), "W>SP 30": ("wesad", "wesadw", "stresspredict", "sp30"), "SP>W 60": ("sp", "stresspredict", "wesadw", "wesad60"), "SP>W 30": ("sp", "stresspredict", "wesadw", "wesad30"),
         "W>SP Kwon": ("wesad", "wesadw", "stresspredict", "spkwon"), "SP>W Kwon": ("splog", "stresspredict", "wesadw", "wesadkwon"),
         "W>C": ("wesad", "wesadw", "campanella", "campanella45"), "C>W": ("campanella", "campanella", "wesadw", "wesad45"), "W>A": ("wesad", "wesadw", "affective", "affective45"), "C>A": ("campanella", "campanella", "affective", "affective45"),
         "A>W": ("affective", "affective", "wesadw", "wesad45"), "A>C": ("affective", "affective", "campanella", "campanella45"), "W>E": ("wesad", "wesadw", "exam", "exam60"),
         "W>S": ("wesad", "wesad", "swell", "swell60"), "W>S 15": ("wesad", "wesad", "swell", "swell15"), "S>W": ("swell", "swell", "wesad", "wesad60ecg")}


def load(sig, mod):
    """signals -> the input of zs3 (3 channels) or zs4 (7 channels); chest WESAD = the files of the final model"""
    d0 = "cache/zs3" if sig == "wesad" else f"cache/zp/{sig}"; names = L.SUBJECTS if sig == "wesad" else sorted(f[:-4] for f in os.listdir(d0)); D = {}
    for n in names:
        z = np.load(f"{d0}/{n}.npz"); N = z["S"].shape[1] // 20; X = (z["S"] if mod is zs3 else np.nan_to_num(zs4.channels(z["S"]))).reshape(-1, N, 20).transpose(1, 0, 2).astype(np.float32); g = np.ones((N, 2), bool); g[:, 0] = z["ok"][0] & (z["q"] > 0.5); g[:, 1] = z["ok"][1]; D[n] = {"X": X, "g": g, "y": np.zeros(N, np.int64)}
    return D


def y5(track, n):
    """label of every 5 s piece, only if the whole piece has one label"""
    y = -np.ones(n, int)
    for a, b, v in track: y[int(np.ceil(a / 5 - 1e-6)):int(np.floor(b / 5 + 1e-6))] = v
    return y


def scores(y, p, who):
    h = p > 0.5; f = lambda a, b, c: [float(roc_auc_score(a, b)), float(f1_score(a, c, average="macro")), float(f1_score(a, c, zero_division=0)), float(balanced_accuracy_score(a, c)), float(accuracy_score(a, c))]
    per = {k: f(y[who == k], p[who == k], h[who == k]) for k in np.unique(who) if len(np.unique(y[who == k])) == 2}; names = ("auroc", "macro_f1", "stress_f1", "balanced_accuracy", "accuracy"); m = np.array(list(per.values()))
    return {"all_windows": dict(zip(names, f(y, p, h))), "mean_per_person": dict(zip(names, m.mean(0).tolist())), "sd_per_person": dict(zip(names, m.std(0).tolist())), "people": len(per), "windows": len(y), "stress_windows": int(y.sum())}


def run(pair):
    out = f"{RES}/{pair.replace('>', '_to_').replace(' ', '_')}.json"
    if os.path.exists(out): print(pair, "already done, skipped"); return
    t0 = time.time(); src, ss, ts, tw = PAIRS[pair]; tr, te = L.TRACK[src](), L.TEST[tw](); A3s, A4s, A3t, A4t = load(ss, zs3), load(ss, zs4), load(ts, zs3), load(ts, zs4)
    S = [k for k in tr if k in A3s and tr[k]]; T = [k for k in te if k in A3t and te[k]]; Y = {k: y5(tr[k], len(A3s[k]["y"])) for k in S}; ok = {k: Y[k] >= 0 for k in S}; y = np.concatenate([Y[k][ok[k]] for k in S]); assert len(S) == len(tr) and len(T) == len(te), (len(S), len(tr), len(T), len(te))

    def fit(Xs, Xt, C):
        f = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(np.concatenate([Xs[k][ok[k]] for k in S]), y); return {k: f.decision_function(Xt[k]) for k in T}

    def net(mod, m): return fit(*({k: pool(mod.embed(m, A[k]), SECS) / 2 for k in K} for A, K in (((A3s if mod is zs3 else A4s), S), ((A3t if mod is zs3 else A4t), T))), 0.001)

    def rnd(mod, seed): set_seed(seed); return mod.get(None, (96, 3, 24))
    Ws, Wt = {k: simple(A3s[k]) for k in S}, {k: simple(A3t[k]) for k in T}; LW = fit(Ws, Wt, 0.01); Q = [net(zs3, zs3.get("p1")), net(zs4, zs4.get("p2")), net(zs4, zs4.get("p3"))]; N = [net(zs3, rnd(zs3, 42)), net(zs4, rnd(zs4, 42)), net(zs4, rnd(zs4, 43))]
    rf = RandomForestClassifier(300, min_samples_leaf=50, class_weight="balanced", n_jobs=4, random_state=42).fit(np.concatenate([Ws[k][ok[k]] for k in S]), y); mean = lambda *M: {k: 1 / (1 + np.exp(-sum(m[k] for m in M) / len(M))) for k in T}
    P = {"StressMAE (main)": mean(*Q, LW), "StressMAE, pre-trained part only": mean(*Q), "no pre-training (main)": mean(*N, LW), "logistic regression": mean(LW), "random forest": {k: rf.predict_proba(Wt[k])[:, 1] for k in T}, "time in recording only": {k: np.linspace(0, 1, len(Wt[k])) for k in T}}
    yy, who = np.array([q[2] for k in T for q in te[k]]), np.array([k for k in T for _ in te[k]]); R = {"pair": pair, "time": time.strftime("%d %b %Y %H:%M"), "source_people": len(S), "source_labelled_5s": [int((y == 0).sum()), int((y == 1).sum())], "scores": {}}; keep = {"y": yy, "who": who}

    def win(p, a, b):
        ix = (np.asarray(a) / 5).astype(int) if b is None else np.arange(int(round(a * 4)), int(round(b * 4))) // 20; return p[np.clip(ix, 0, len(p) - 1)].mean()
    for n, p in P.items(): v = np.array([win(p[k], a, b) for k in T for a, b, _ in te[k]]); keep[n] = v; R["scores"][n] = scores(yy, v, who)
    os.makedirs(RES, exist_ok=True); json.dump(R, open(out, "w"), indent=1); np.savez(out.replace(".json", ".npz"), **keep); print(f"\n{pair}: {len(S)} people -> {len(T)} people, {len(yy)} windows ({time.time() - t0:.0f} s)")
    for n, r in R["scores"].items(): a, b = r["all_windows"], r["mean_per_person"]; print(f"  {n:34s} all windows: AUROC {a['auroc']:.3f} macro F1 {a['macro_f1']:.3f} stress F1 {a['stress_f1']:.3f} bal.acc {a['balanced_accuracy']:.3f} | per person: AUROC {b['auroc']:.3f} macro F1 {b['macro_f1']:.3f}", flush=True)


if __name__ == "__main__":
    for p in (sys.argv[2:] if len(sys.argv) > 2 else PAIRS): run(p)
