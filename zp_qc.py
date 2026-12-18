"""Wrist heart rate against chest ECG heart rate in WESAD (no stress labels): which pulse-peak finder is closest. Choice uses heart rate only."""
import os, pickle, numpy as np
from scipy.signal import butter, filtfilt, find_peaks, resample_poly
from scipy.ndimage import uniform_filter1d, median_filter
import run_experiments as rx, zs3_data as Z, zp_data as P


def det(lo, hi, w1, w2, beta=0.02):
    B = butter(3, (lo / 50, hi / 50), "band")
    def f(x):
        e = filtfilt(*B, np.nan_to_num(x)); s = np.clip(e, 0, None) ** 2; a, b = uniform_filter1d(s, w1), uniform_filter1d(s, w2); on = a > b + beta * uniform_filter1d(s, 1000); d = np.diff(np.r_[0, on.astype(int), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]; k = en - st >= w1
        pk = np.array([i + int(np.argmax(e[i:j])) for i, j in zip(st[k], en[k])], int); keep = [0]
        for i in range(1, len(pk)):
            if pk[i] - pk[keep[-1]] >= 33: keep.append(i)
            elif e[pk[i]] > e[pk[keep[-1]]]: keep[-1] = i
        return pk[keep], e
    return f


def spec(x, t4):
    """heart rate from the pulse spectrum in 12 s windows, smooth path (Viterbi), one value per second"""
    from scipy.signal import stft
    B = butter(3, (0.6 / 50, 4 / 50), "band"); e = filtfilt(*B, np.nan_to_num(x)); e = e / (np.sqrt(uniform_filter1d(e ** 2, 800)) + 1e-9); f, t, S = stft(e, 100, nperseg=1000, noverlap=900, nfft=8192); k = (f > 0.7) & (f < 3.0); f, A = f[k], np.abs(S[:, :][k]); h = np.abs(S)[np.clip(np.round(2 * f / (100 / 8192)).astype(int), 0, len(S) - 1)]
    L = np.log(A + 0.5 * h + 1e-6); L -= L.mean(0); m = len(f); st = f[1] - f[0]; D = (np.subtract.outer(np.arange(m), np.arange(m)) * st * 60) ** 2 / (2 * 3.0 ** 2); s = L[:, 0] * 3; bp = []
    for i in range(1, L.shape[1]): q = s[:, None] - D; j = q.argmax(0); bp.append(j); s = q[j, np.arange(m)] + 3 * L[:, i]
    p = [int(s.argmax())]
    for j in bp[::-1]: p.append(int(j[p[-1]]))
    return np.interp(t4, t, f[np.array(p[::-1])] * 60)


C = {"Elgendi 0.5-8 Hz": det(0.5, 8, 11, 67), "0.5-5 Hz": det(0.5, 5, 11, 67), "0.7-3.5 Hz": det(0.7, 3.5, 11, 67), "0.7-3.5 Hz, 80": det(0.7, 3.5, 15, 80)}; R = {k: [] for k in [*C, "spectrum path"]}
for s in rx.SUBJECTS:
    with open(os.path.join(rx.WESAD_DIR, s, f"{s}.pkl"), "rb") as f: b = np.asarray(pickle.load(f, encoding="latin1")["signal"]["wrist"]["BVP"]).ravel().astype(float)
    c = np.load(f"cache/zs3/{s}.npz"); ref, q = c["hr"], np.repeat(c["q"], 20); x = resample_poly(b, 25, 16); sm = lambda v: uniform_filter1d(v, 120)
    for k in R:
        if k in C:
            Z.beats = C[k]; h, _, g = Z.heart(x); g = g.mean()
        else: n4 = len(x) // 25; h = spec(x, (np.arange(n4) + 0.5) * 0.25); g = 1
        n = min(len(h), len(ref)); ok = q[:n] > 0.9; a, r = sm(h[:n])[ok], sm(ref[:n])[ok]; R[k].append((np.corrcoef(a, r)[0, 1], np.median(np.abs(a - r)), np.mean(np.abs(a - r) < 5), g))
for k, v in R.items(): v = np.array(v); print(f"{k:20s} correlation over 30 s: mean {v[:, 0].mean():.3f} worst {v[:, 0].min():.3f} | median error {v[:, 1].mean():.2f} beats/min | within 5: {v[:, 2].mean():.2f} | good beats {v[:, 3].mean():.2f}")
