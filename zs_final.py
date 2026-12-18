#!/usr/bin/env python3
"""The one-time zero-shot test (rule: results/zs/prereg_zero_shot.txt, choices: results/zs/prereg_zero_shot_final.txt).
  python zs_final.py dry     -> rehearsal on the DEVELOPMENT people, must give the known scores
  python zs_final.py final   -> the 154 final test recordings, ONCE (stops if the result file exists)"""
import json, os, sys, time, warnings
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import zs, zs3, zs4
from zs3_wide import simple, pool
from run_experiments import SUBJECTS, set_seed
warnings.filterwarnings("ignore"); torch.set_num_threads(4); mode = sys.argv[1]; OUT = f"{zs.RES}/final_result.json" if mode == "final" else f"{zs.RES}/dry_result.json"
if mode == "final" and os.path.exists(OUT): sys.exit("the final test was already opened, stopped")
SECS = (5, 30, 60, 120); test = zs.people("test" if mode == "final" else "dev"); names = SUBJECTS + test
A3, A4, A0 = zs3.load(names), zs4.load(names), zs.load(names); T = {k: A4[k] for k in test}; ok = {s: A4[s]["y"] >= 0 for s in SUBJECTS}; y = np.concatenate([A4[s]["y"][ok[s]] for s in SUBJECTS])
assert len(T) == len(test) and all((d["y"] == 1).any() and (d["y"] == 0).any() for d in T.values()); cat = lambda X: np.concatenate([X[s][ok[s]] for s in SUBJECTS])


def fit(X, C):
    f = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(cat(X), y); return {s: f.decision_function(X[s]) for s in T}, f


def mean(*L): return {s: 1 / (1 + np.exp(-sum(l[s] for l in L) / len(L))) for s in T}


def smooth(p, stay):
    l = np.stack([1 - p, p], 1).clip(1e-3); n = len(p); M = np.array([[stay, 1 - stay], [1 - stay, stay]]); f = np.zeros((n, 2)); b = np.ones((n, 2)); f[0] = l[0] / l[0].sum()
    for i in range(1, n): f[i] = l[i] * (f[i - 1] @ M); f[i] /= f[i].sum()
    for i in range(n - 2, -1, -1): b[i] = M @ (l[i + 1] * b[i + 1]); b[i] /= b[i].sum()
    g = f * b; return g[:, 1] / g.sum(1)


def net(mod, m, A): return fit({s: pool(mod.embed(m, d), SECS) / 2 for s, d in A.items()}, 0.001)[0]


def rnd(mod, seed):
    set_seed(seed); return mod.get(None, (96, 3, 24))


W = {k: simple(d) for k, d in A3.items()}; LW, lr = fit(W, 0.01); L = {"b1": net(zs3, zs3.get("b1"), A3), "c1": net(zs4, zs4.get("c1"), A4), "c2": net(zs4, zs4.get("c2"), A4)}
N = [net(zs3, rnd(zs3, 42), A3), net(zs4, rnd(zs4, 42), A4), net(zs4, rnd(zs4, 43), A4)]
rf = RandomForestClassifier(300, min_samples_leaf=50, class_weight="balanced", n_jobs=4, random_state=42).fit(cat(W), y); RF = {s: rf.predict_proba(W[s])[:, 1] for s in T}
X0 = {k: zs.ctx(d["F"], True) for k, d in A0.items()}; r0 = RandomForestClassifier(300, min_samples_leaf=10, class_weight="balanced", n_jobs=4, random_state=42).fit(cat(X0), y)
U = {k: d for k, d in zs3.load(zs.people("pretrain")).items() if d["ok"].all() and d["q"].mean() > 0.8}; AU = np.concatenate([simple(d) for d in U.values()]); pu = lr.predict_proba(AU)[:, 1]   # forest taught by logistic regression
st = RandomForestRegressor(200, min_samples_leaf=50, n_jobs=4, random_state=42, max_features=0.33).fit(np.r_[cat(W), AU], np.r_[y, pu], sample_weight=np.r_[np.where(y == 1, (y == 0).sum() / (y == 1).sum(), 1.0) * len(AU) / len(y) / 2, np.ones(len(AU))])
P = {"StressMAE (main)": mean(*L.values(), LW), "StressMAE, pre-trained part only": mean(*L.values()), "no pre-training (main)": mean(*N, LW), "no pre-training, network only": mean(*N),
     "random forest": {k: smooth(v, 0.9) for k, v in RF.items()}, "random forest, no smoothing": RF, "random forest, first input": {s: r0.predict_proba(X0[s])[:, 1] for s in T}, "random forest taught by logistic regression": {s: st.predict(W[s]) for s in T},
     "logistic regression": {k: smooth(v, 0.95) for k, v in mean(LW).items()}, "time in session only": {k: np.linspace(0, 1, len(d["y"])) for k, d in T.items()}}
M = {n: {k: zs.metrics(T[k]["y"], p[k]) for k in T} for n, p in P.items()}; S = ("S1_", "S2_"); res = {"mode": mode, "time": time.strftime("%d %b %Y %H:%M"), "recordings": {s: sum(k.startswith(s) for k in T) for s in S}, "scores": {}, "tests": {}}
print(mode, res["recordings"], "\nAUROC / macro F1 / balanced accuracy")
for n in P:
    per = [np.mean([M[n][k] for k in T if k.startswith(s)], 0) for s in S]; a = np.mean(per, 0); res["scores"][n] = {"both": a.tolist(), "study1": per[0].tolist(), "study2": per[1].tolist()}; f = lambda v: "/".join(f"{x:.3f}" for x in v); print(f"{n:44s} both {f(a)} | study 1 {f(per[0])} | study 2 {f(per[1])}")


def test_(a, b):
    ds = [np.array([M[a][k][0] - M[b][k][0] for k in T if k.startswith(s)]) for s in S]; rng = np.random.default_rng(42); bt = np.mean([rng.choice(d, (10000, len(d))).mean(1) for d in ds], 0); lo, hi = np.percentile(bt, [2.5, 97.5]); d = np.concatenate(ds); m = np.mean([x.mean() for x in ds])
    v = "CLEAR WIN" if m > 0 and lo > 0 else "HIGHER, NOT CLEAR" if m > 0 else "NO WIN"; res["tests"][f"{a} vs {b}"] = {"diff": m, "lo": lo, "hi": hi, "better": int((d > 1e-9).sum()), "worse": int((d < -1e-9).sum()), "verdict": v}
    print(f"{a} vs {b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}], better {int((d > 1e-9).sum())}, worse {int((d < -1e-9).sum())}, study 1 {ds[0].mean():+.3f}, study 2 {ds[1].mean():+.3f} -> {v}")


print("\nMAIN"); test_("StressMAE (main)", "random forest"); test_("StressMAE (main)", "no pre-training (main)"); print("\nALSO DECLARED BEFORE")
for b in ("random forest, no smoothing", "random forest, first input", "random forest taught by logistic regression", "logistic regression"): test_("StressMAE (main)", b)
for b in ("random forest", "no pre-training, network only", "logistic regression"): test_("StressMAE, pre-trained part only", b)
json.dump(res, open(OUT, "w"), indent=1); np.savez(OUT.replace(".json", "_scores.npz"), **{f"{n}|{k}": v for n, p in P.items() for k, v in p.items()})
