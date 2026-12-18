#!/usr/bin/env python3
"""All wristband (Empatica E4) signals at 4 Hz, not normalised, for the second version of the dataset-to-dataset tests. Signals only, no labels.
  python zp2_data.py <dataset> ...     wesadw stresspredict campanella affleft physio physioex
Per person cache/zp2/<dataset>/<person>.npz: hr, dv (beat change), good (beat quality), eda, temp, mot (movement), amp (log pulse size), ibi (beat interval, s), seg (session of every 4 Hz sample), len (s per session), t0
affleft = AffectiveROAD, LEFT wrist, as the thesis of Calza-Metre (pulse samples 5 694 304, thesis 5 693 652)."""
import glob, os, pickle, sys, time, zipfile
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import resample_poly
import zp_data as B, zs3_data as Z
D = "data_new"; OUT = "cache/zp2"
AF = f"{D}/affective_road/x/AffectiveROAD_Data/Database/E4"


def table(t):
    """E4 text -> numbers, one row per line, all columns; only the first dot of a number counts (Campanella)"""
    f = lambda x: float(x) if x.count(".") < 2 else float(x.replace(".", "@", 1).replace(".", "").replace("@", "."))
    return np.array([[f(c) for c in r.split(",")] for r in t.split("\n") if r.strip()], float)


def pulse(bvp):
    """heart rate, beat change and quality as in zp_data; plus log pulse size (top minus lowest point before it) and beat interval, both filled between good beats"""
    h, v, g = B.heart_wrist(bvp); x = resample_poly(np.nan_to_num(bvp), 25, 16); pk, e = B.beats_ppg(x); n = len(h); t = np.arange(n) / 4; a, i = np.zeros(n), np.full(n, 0.8)
    if len(pk) > 20:
        A = np.log(np.array([e[p] - e[max(0, p - 60):p + 1].min() for p in pk]) + 1e-3); R = np.diff(pk) / 100; m = (pk[1:] + pk[:-1]) / 200; gp = g[np.clip((pk / 25).astype(int), 0, n - 1)] > 0.5; gr = g[np.clip((m * 4).astype(int), 0, n - 1)] > 0.5; gr &= (R > 0.33) & (R < 1.6)
        if gr.sum() > 20: gr &= np.abs(R - np.interp(m, m[gr], median_filter(R[gr], 11))) < 0.25 * R
        if gp.sum() > 20: a = np.interp(t, pk[gp] / 100, median_filter(A[gp], 5))
        if gr.sum() > 20: i = np.interp(t, m[gr], R[gr])
    return h, v, g, a, i


def motion(acc):
    """32 Hz, 1/64 g -> 4 Hz: mean absolute change of the three axes inside each quarter second, in g"""
    a = np.nan_to_num(acc) / 64; d = np.abs(np.diff(a, axis=0, prepend=a[:1])).sum(1); n = len(d) // 8; return d[:n * 8].reshape(n, 8).mean(1)


def session(bvp, eda, temp, acc, cut=None):
    s = dict(zip(("hr", "dv", "good", "amp", "ibi"), pulse(bvp))); s["eda"], s["temp"], s["mot"] = np.nan_to_num(eda), np.nan_to_num(temp), motion(acc); n = min(map(len, s.values())) // 20 * 20
    if cut: n = min(n, cut // 20 * 20)
    return {k: v[:n].astype(np.float32) for k, v in s.items()}


def save(ds, name, P, t0=()):
    os.makedirs(f"{OUT}/{ds}", exist_ok=True); L = [len(p["hr"]) for p in P]; o = {k: np.concatenate([p[k] for p in P]) for k in P[0]}; np.savez(f"{OUT}/{ds}/{name}.npz", **o, seg=np.repeat(np.arange(len(P)), L).astype(np.int16), len=np.array(L) / 4, t0=np.array(t0, float))
    print(f"{ds} {name}: {sum(L) / 240:.1f} min, sessions {len(P)}, good beats {o['good'].mean():.2f}, heart rate {np.median(o['hr']):.0f}, skin {np.median(o['eda']):.2f} uS, temp {np.median(o['temp']):.1f}, movement {np.median(o['mot']):.3f}, pulse size sd {o['amp'].std():.2f}", flush=True)


def e4(read, cut=None):
    b, s, t, a = (table(read(k)) for k in ("BVP", "EDA", "TEMP", "ACC")); return session(b[2:, 0], s[2:, 0], t[2:, 0], a[2:, :3], cut), s[0, 0]


def folder(d): return lambda k: open(f"{d}/{k}.csv").read()


def zipped(z):
    m = {os.path.basename(n): n for n in z.namelist() if "MACOSX" not in n}; return lambda k: z.read(m[f"{k}.csv"]).decode()


def wesadw():
    import run_experiments as rx
    for s in rx.SUBJECTS:
        with open(os.path.join(rx.WESAD_DIR, s, f"{s}.pkl"), "rb") as f: w = pickle.load(f, encoding="latin1")["signal"]["wrist"]
        save("wesadw", s, [session(*(np.asarray(w[k], float).ravel() for k in ("BVP", "EDA", "TEMP")), np.asarray(w["ACC"], float))])


def stresspredict():
    for d in sorted(glob.glob(f"{D}/stress_predict/Raw_data/S*")): s, t = e4(folder(d)); save("stresspredict", os.path.basename(d), [s], [t])


def campanella():
    for d in sorted(glob.glob(f"{D}/campanella/x/Subjects/subject_*")):
        b, s, t, a = (table(folder(d)(k)) for k in ("BVP", "EDA", "TEMP", "ACC")); save("campanella", os.path.basename(d), [session(b[:, 0], s[:, 0], t[:, 0], a[:, :3])])


def affleft():
    for d in sorted(glob.glob(f"{AF}/*-E4-Drv*")): p = [e4(zipped(zipfile.ZipFile(f))) for f in sorted(glob.glob(f"{d}/Left*.zip"))]; save("affleft", "Drv" + d.split("Drv")[1], [x[0] for x in p], [x[1] for x in p])


def physio(kind="STRESS", out="physio"):
    """PhysioNet wearable stress data; S02: the files repeat themselves from skin row 6195 on (authors' note); f14 = two recordings of one person"""
    z = zipfile.ZipFile(f"{D}/physio_stress/d.zip"); N = z.namelist(); K = sorted({n.split(f"/{kind}/")[1].split("/")[0] for n in N if f"/{kind}/" in n and n.endswith(".csv")})

    def one(k):
        def read(s):
            t = z.read([n for n in N if n.endswith(f"/{kind}/{k}/{s}.csv")][0]).decode().split("\n"); return "\n".join(["0"] + t[1:]) if s != "ACC" else "\n".join(["0,0,0"] + t[1:])
        return e4(read, 6194 if (kind, k) == ("STRESS", "S02") else None)[0]
    for p in sorted({k.split("_")[0] for k in K}): save(out, p, [one(k) for k in K if k.split("_")[0] == p])


def physioex(): physio("AEROBIC", "physioaer"); physio("ANAEROBIC", "physioana")


if __name__ == "__main__":
    for k in sys.argv[1:]: t = time.time(); globals()[k](); print(k, "done", round(time.time() - t), "s", flush=True)
