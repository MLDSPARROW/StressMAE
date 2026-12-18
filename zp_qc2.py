"""second round, still heart rate only: agreement of several finders, movement-free beats"""
import os, pickle, numpy as np
from scipy.signal import resample_poly
from scipy.ndimage import uniform_filter1d, median_filter
import run_experiments as rx, zs3_data as Z
from zp_qc_det import det
DET = [det(0.7, 3.5, 11, 67), det(0.5, 5, 11, 67), det(0.9, 3, 13, 60), det(0.6, 8, 11, 67)]


def hr_of(d, x):
    Z.beats = d; return Z.heart(x)


def many(x, tol):
    H = [hr_of(d, x) for d in DET]; h = np.stack([a[0] for a in H]); g = np.stack([a[2] for a in H]); m = np.median(h, 0); ag = (np.abs(h - m) < tol).mean(0); good = (ag >= 0.75) & (g.mean(0) > 0.5); return m, H[0][1], good


def fill(h, good, n4):
    return np.interp(np.arange(n4), np.where(good)[0], h[good]) if good.sum() > 100 else h


def clean(h, good, k, lim):
    h = fill(h, good, len(h)); m = median_filter(h, k); g2 = good & (np.abs(h - m) < lim); return fill(h, g2, len(h)), g2


V = {"one finder 0.7-3.5": lambda x: (lambda a: (a[0], a[2] > 0.5))(hr_of(DET[0], x)),
     "one finder, 60 s median check 12": lambda x: (lambda a: clean(a[0], a[2] > 0.5, 241, 12))(hr_of(DET[0], x)),
     "four finders agree": lambda x: (lambda a: (fill(a[0], a[2], len(a[0])), a[2]))(many(x, 4)),
     "four finders agree, 60 s median check 12": lambda x: (lambda a: clean(a[0], a[2], 241, 12))(many(x, 4)),
     "four finders agree, 120 s median check 15": lambda x: (lambda a: clean(a[0], a[2], 481, 15))(many(x, 4))}
if __name__ == "__main__":
    R = {k: [] for k in V}
    for s in rx.SUBJECTS:
        with open(os.path.join(rx.WESAD_DIR, s, f"{s}.pkl"), "rb") as f: b = np.asarray(pickle.load(f, encoding="latin1")["signal"]["wrist"]["BVP"]).ravel().astype(float)
        c = np.load(f"cache/zs3/{s}.npz"); ref, q = c["hr"], np.repeat(c["q"], 20); x = resample_poly(b, 25, 16); sm = lambda v: uniform_filter1d(v, 120)
        for k in V:
            h, g = V[k](x); n = min(len(h), len(ref)); ok = q[:n] > 0.9; a, r = sm(h[:n])[ok], sm(ref[:n])[ok]; R[k].append((np.corrcoef(a, r)[0, 1], np.median(np.abs(a - r)), np.mean(np.abs(a - r) < 5), g.mean()))
    for k, v in R.items(): v = np.array(v); print(f"{k:42s} correlation over 30 s: mean {v[:, 0].mean():.3f} worst {v[:, 0].min():.3f} | median error {v[:, 1].mean():.2f} | within 5: {v[:, 2].mean():.2f} | good {v[:, 3].mean():.2f}")
