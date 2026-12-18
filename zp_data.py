#!/usr/bin/env python3
"""Signals for the dataset-to-dataset tests: heart rate, beat change and skin level at 4 Hz, exactly the inputs of the final zero-shot model (zs3_data.py).
Wrist datasets (Empatica E4): beats from the blood-volume pulse at 64 Hz, skin signal at 4 Hz. Chest datasets: ECG, as before.
  python zp_data.py <dataset> ...   wesadw stresspredict campanella affective exam swell   -> cache/zp/<dataset>/<person>.npz (S, hr, q, ok, seg = session of every 5 s window)
Labels are NOT made here, only signals."""
import glob, io, os, pickle, re, sys, time, zipfile
import numpy as np
from scipy.signal import butter, filtfilt, resample_poly, sosfiltfilt
from scipy.ndimage import median_filter, uniform_filter1d
import zs3_data as Z
D = "data_new"; OUT = "cache/zp"; SOS = butter(4, 1 / 2, output="sos")
BP = butter(3, (0.7 / 50, 3.5 / 50), "band")   # band chosen by agreement with the chest ECG heart rate in WESAD (zp_qc.py, zp_qc2.py), no stress labels


def beats_ppg(x):
    """pulse peaks at 100 Hz (Elgendi 2013: squared band-passed pulse, short against long moving average), then the top of every pulse"""
    e = filtfilt(*BP, np.nan_to_num(x)); s = np.clip(e, 0, None) ** 2; a, b = uniform_filter1d(s, 11), uniform_filter1d(s, 67); on = a > b + 0.02 * uniform_filter1d(s, 1000); d = np.diff(np.r_[0, on.astype(int), 0])
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]; k = en - st >= 11; pk = np.array([i + int(np.argmax(e[i:j])) for i, j in zip(st[k], en[k])], int)
    if len(pk) < 3: return pk, e
    keep = [0]                                                     # two peaks closer than 0.33 s: keep the higher one
    for i in range(1, len(pk)):
        if pk[i] - pk[keep[-1]] >= 33: keep.append(i)
        elif e[pk[i]] > e[pk[keep[-1]]]: keep[-1] = i
    return pk[keep], e


def heart_wrist(bvp):
    """as for ECG, then pieces more than 12 beats/min away from the median of the surrounding 60 s are treated as movement and filled in"""
    old = Z.beats; Z.beats = beats_ppg
    try: h, v, g = Z.heart(resample_poly(np.nan_to_num(bvp), 25, 16))
    finally: Z.beats = old
    fill = lambda x, ok: np.interp(np.arange(len(x)), np.where(ok)[0], x[ok]) if ok.sum() > 100 else x
    ok = g > 0.5; f = fill(h, ok); ok = ok & (np.abs(f - median_filter(f, 241)) < 12); return fill(h, ok), fill(v, ok), ok.astype(float)


def skin4(e):
    """wrist skin signal, already 4 Hz; below 1 Hz only, as for the chest signal"""
    return sosfiltfilt(SOS, np.nan_to_num(e)) if len(e) > 30 else np.nan_to_num(e)


def save(ds, name, parts):
    """parts = one (hr, dv, good, eda) at 4 Hz per session of the person; normalised together with the person's own unlabelled data"""
    P = []
    for i, (h, v, g, e) in enumerate(parts):
        n = min(map(len, (h, v, g, e))) // 20
        if n > 0: P.append((h[:n * 20], v[:n * 20], g[:n * 20], e[:n * 20], np.full(n, i)))
    h, v, g, e, seg = (np.concatenate(c) for c in zip(*P)); sd = lambda x: np.clip((x - x.mean()) / (x.std() + 1e-6), -8, 8); n = len(seg); ok = np.array([bool((h > 0).any()), bool(e.std() > 1e-4)])
    os.makedirs(f"{OUT}/{ds}", exist_ok=True); np.savez(f"{OUT}/{ds}/{name}.npz", S=np.stack([sd(h), sd(v), sd(e)]).astype(np.float32), hr=h.astype(np.float32), q=g.reshape(n, 20).mean(1).astype(np.float32), ok=ok, seg=seg)
    print(f"{ds} {name}: {n * 5 / 60:.1f} min, sessions {len(P)}, good beats {g.mean():.2f}, median heart rate {np.median(h):.0f}, skin sd {e.std():.3f}, ok {ok.tolist()}", flush=True)


def e4(read):
    """read(name) -> text lines of an E4 file, first two lines = start time and rate"""
    b, s = read("BVP"), read("EDA"); return (*heart_wrist(b[2:]), skin4(s[2:])), float(s[0])


def nums(t):
    """some Campanella files have a wrong thousands dot (1.038.145 = 1.038145): only the first dot counts"""
    f = lambda x: float(x) if x.count(".") < 2 else float(x.replace(".", "@", 1).replace(".", "").replace("@", ".")); return np.array([f(x.split(",")[0]) for x in t.split()], float)


def wesadw():
    import run_experiments as rx
    for s in rx.SUBJECTS:
        with open(os.path.join(rx.WESAD_DIR, s, f"{s}.pkl"), "rb") as f: w = pickle.load(f, encoding="latin1")["signal"]["wrist"]
        save("wesadw", s, [(*heart_wrist(np.asarray(w["BVP"]).ravel().astype(float)), skin4(np.asarray(w["EDA"]).ravel().astype(float)))])


def stresspredict():
    for d in sorted(glob.glob(f"{D}/stress_predict/Raw_data/S*")): save("stresspredict", os.path.basename(d), [e4(lambda k: nums(open(f"{d}/{k}.csv").read()))[0]])


def campanella():
    for d in sorted(glob.glob(f"{D}/campanella/x/Subjects/subject_*")):
        b, s = nums(open(f"{d}/BVP.csv").read()), nums(open(f"{d}/EDA.csv").read()); save("campanella", os.path.basename(d), [(*heart_wrist(b), skin4(s))])


def affective():
    for d in sorted(glob.glob(f"{D}/affective_road/x/AffectiveROAD_Data/Database/E4/*-E4-Drv*")):
        z = zipfile.ZipFile(f"{d}/Right.zip"); m = {os.path.basename(n): n for n in z.namelist() if "MACOSX" not in n}; save("affective", "Drv" + d.split("Drv")[1], [e4(lambda k: nums(z.read(m[f"{k}.csv"]).decode()))[0]])


def exam():
    for d in sorted(glob.glob(f"{D}/exam_stress/x/Data/S*")): save("exam", os.path.basename(d), [e4(lambda k: nums(open(f"{d}/{s}/{k}.csv").read()))[0] for s in ("Midterm 1", "Final")])


def swell():
    """session i = condition block c(i+1); ECG and skin were stored at 100 Hz"""
    for p in range(1, 26):
        parts = []
        for c in (1, 2, 3):
            q = []
            for f in (f"cache/swell100/pp{p}_c{c}.npz", f"cache/swell100/pp{p}_c{c}_cont.npz"):
                if os.path.exists(f): z = np.load(f); n = len(z["ecg"]) // 25; q.append((*Z.heart(z["ecg"].astype(float)), z["eda"][:n * 25].reshape(-1, 25).mean(1)))
            parts.append(tuple(np.concatenate(x) for x in zip(*[tuple(y[:min(map(len, t))] for y in t) for t in q])) if q else (np.zeros(0),) * 4)
        if all(len(x[0]) > 1200 for x in parts): save("swell", f"pp{p}", parts)
        else: print("swell pp", p, "left out, minutes per block:", [len(x[0]) // 240 for x in parts])


if __name__ == "__main__":
    for k in sys.argv[1:]: t = time.time(); globals()[k](); print(k, "done", round(time.time() - t), "s", flush=True)
