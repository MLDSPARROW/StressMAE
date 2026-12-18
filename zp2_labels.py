#!/usr/bin/env python3
"""Labels for the second version.   python zp2_labels.py -> counts only, no scores
affleft: exactly as the thesis (p. 83): rating above 0.75 = stress, ALL other samples of the whole left-wrist recording = no stress (checked by the number of samples, not by scores).
physio:  the stress tasks marked by the authors in their notebook = stress; baseline and the two rests = no stress; the short gaps between the marks have no label. f07 is left out (pulse and temperature sensor covered, authors' note)."""
import csv, os, zipfile
import numpy as np
import zp_labels as L
B = f"{L.D}/affective_road/x/AffectiveROAD_Data/Database"


def affleft():
    A = {r["Drive-id"]: int(r["Z_Start"]) for r in L.DR(f"{B}/E4/Annot_E4_Left.csv")}; S = {r["Drive_id"]: int(r["Z_Start"]) for r in L.DR(f"{B}/Subj_metric/Annot_Subjective_metric.csv")}; O = {}
    for k in A:
        v = np.array([float(x) if x not in ("NA", "NaN") else 0 for x in open(f"{B}/Subj_metric/SM_{k}.csv").read().split()[1:]]); z = np.load(f"cache/zp2/affleft/{k}.npz"); seg, t0 = z["seg"], z["t0"]; y = np.zeros(len(seg), int)
        for i in range(len(t0)):
            j = np.where(seg == i)[0]; q = np.arange(len(j)) + round((t0[i] - t0[0]) * 4) - A[k] + S[k] - 1; ok = (q >= 0) & (q < len(v)); y[j[ok]] = v[q[ok]] > 0.75
        O[k] = L.runs(y, 4)
    return O


def physio():
    z = zipfile.ZipFile("data_new/physio_stress/d.zip"); N = z.namelist(); O = {}
    for f in sorted(os.listdir("cache/zp2/physio")):
        p = f[:-4]; c = np.load(f"cache/zp2/physio/{f}"); off = 0; k = p
        if p == "f07": continue
        if p == "f14": off, k = float(c["len"][0]), "f14_b"
        r = lambda s: [x.strip() for x in z.read([n for n in N if n.endswith(f"/STRESS/{k}/{s}.csv")][0]).decode().split("\n") if x.strip()]; t0 = np.datetime64(r("EDA")[0].split(",")[0]); t = [0] + [float((np.datetime64(x) - t0) / np.timedelta64(1, "s")) + off for x in r("tags")]; end = len(c["hr"]) / 4
        T = [(1, 2, 0), (3, 4, 1), (4, 5, 0), (5, 6, 1), (6, 7, 0), (7, 8, 1), (9, 10, 1), (11, 12, 1)] if p[0] == "S" else [(0, 1, 0), (2, 3, 1), (3, 4, 0), (4, 5, 1), (6, 7, 1), (7, 8, 0), (8, 9, 1)]
        O[p] = [(t[a], min(t[b], end), v) for a, b, v in T if t[a] < end]
    return O


if __name__ == "__main__":
    for n, f in (("affleft", affleft), ("physio", physio)):
        T = f(); w = {k: L.slide(t, 45, 11.25, 0.7) for k, t in T.items()}; y = np.array([q[2] for v in w.values() for q in v]); m = [sum(b - a for t in T.values() for a, b, v in t if v == k) / 60 for k in (0, 1)]
        print(n, "people", len(T), "minutes no stress / stress", np.round(m).tolist(), "| 45 s windows", len(y), np.bincount(y).tolist(), "people with both", sum(len({q[2] for q in v}) == 2 for v in w.values()))
        print("   stress share per person:", {k: round(sum(b - a for a, b, v in t if v) / sum(b - a for a, b, v in t), 2) for k, t in T.items()})
