#!/usr/bin/env python3
"""Beat-level inputs for the new architecture: continuous heart rate and skin signal at 4 Hz, per recording, label-free per-person normalisation.
  python zs3_data.py build   -> cache/zs3/<rec>.npz: S (channels, time at 4 Hz), q (share of good beats per 5 s window); y, ok as in cache/zs"""
import glob, os, sys, time
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, medfilt
from scipy.ndimage import uniform_filter1d
import zs
OUT = "cache/zs3"; B5 = butter(3, (5 / 50, 20 / 50), "band")


def beats(x):
    """R peaks of a whole recording at 100 Hz: band-pass, squared slope, adaptive height, refractory 0.3 s"""
    e = filtfilt(*B5, np.nan_to_num(x)); a = uniform_filter1d(np.gradient(e) ** 2, 10); env = uniform_filter1d(a, 800) + 1e-12
    r = a / env; pk, _ = find_peaks(np.clip(r, 0, 12), distance=33, height=1.2)
    c = [max(p - 8, 0) + int(np.argmax(np.abs(e[max(p - 8, 0):p + 9]))) for p in pk]; return np.unique(c), e


def heart(x):
    """-> heart rate at 4 Hz (beats/min), local beat-to-beat change at 4 Hz, share of good beats at 4 Hz"""
    n4 = len(x) // 25; t4 = (np.arange(n4) + 0.5) * 0.25; pk, e = beats(x); t = pk / 100.0; rr = np.diff(t); m = (t[1:] + t[:-1]) / 2
    if len(rr) < 20: return np.zeros(n4), np.zeros(n4), np.zeros(n4)
    med = medfilt(rr, 11 if len(rr) > 11 else 3); good = (rr > 0.33) & (rr < 1.8) & (np.abs(rr - med) < 0.25 * med); good4 = np.interp(t4, m, good.astype(float))
    if good.sum() < 20: return np.zeros(n4), np.zeros(n4), np.zeros(n4)
    hr = np.interp(t4, m[good], 60 / rr[good]); d = np.abs(np.diff(rr)); gd = good[1:] & good[:-1]
    dv = np.interp(t4, t[1:-1][gd], np.log(d[gd] * 1000 + 5)) if gd.sum() > 10 else np.zeros(n4)
    return hr, dv, good4


def one(a):
    name, f = a; z = np.load(f); sig = z["sig"][:2]; d = np.load(f"{zs.CACHE}/{name}.npz"); n = len(d["y"]); N = n * 20; ok_e, ok_g = d["ok"]
    hr, dv, g4 = heart(sig[0]) if ok_e else (np.zeros(N),) * 3; eda = sig[1][: n * 500].reshape(-1, 25).mean(1) if ok_g else np.zeros(N)
    nz = lambda v: np.clip((v - np.median(v)) / (1.4826 * np.median(np.abs(v - np.median(v))) + 0.25 * v.std() + 1e-6), -8, 8); sd = lambda v: np.clip((v - v.mean()) / (v.std() + 1e-6), -8, 8)
    S = np.stack([sd(hr[:N]), sd(dv[:N]), sd(eda)]).astype(np.float32); np.savez(f"{OUT}/{name}.npz", S=S, hr=hr[:N].astype(np.float32), q=g4[:N].reshape(n, 20).mean(1).astype(np.float32), y=d["y"], ok=d["ok"], F=d["F"]); return name, float(g4.mean()), float(np.median(hr))


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    J = [(s, f"cache/multi/{s}.npz") for s in zs.SUBJECTS] + [(os.path.basename(f)[:-4], f) for f in sorted(glob.glob("cache/popane/*.npz"))]
    with ProcessPoolExecutor(6) as ex: R = list(ex.map(one, J, chunksize=8))
    g = np.array([r[1] for r in R]); h = np.array([r[2] for r in R]); print(len(R), "recordings,", round(time.time() - t0), "s; good beats: median", np.median(g).round(3), "5th percentile", np.percentile(g, 5).round(3), "| below 0.8:", int((g < 0.8).sum()))
    print("median heart rate, percentiles 1/25/50/75/99:", np.percentile(h, [1, 25, 50, 75, 99]).round(0), "| WESAD:", [(r[0], round(r[1], 2), round(r[2])) for r in R[:15]])
