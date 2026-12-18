#!/usr/bin/env python3
"""One more published comparison (18 Dec 2026; rule: results/zs/prereg_pairs_new.txt). Method unchanged: zp_test.run (version 1).
PhysioNet wearable stress data (Hongn et al.), STRESS sessions -> WESAD wrist, as Abu Owida et al. (Sensors 2026, 26, 7340).
  python zp4_new.py data | count | run"""
import os, sys
import numpy as np
import zp_data as B, zp_labels as L, zp2_labels as L2, zp_test as T


def abu30():
    """their WESAD windows: label runs of at least 60 s of baseline, TSST, amusement and meditation; 30 s windows, 15 s step,
    from the start of each block; TSST = stress, all other blocks = rest"""
    return {s: [(t, t + 30, int(v == 2)) for a, b, v in L.runs(l, 4) if v in (1, 2, 3, 4) and b - a >= 60 for t in np.arange(a, b - 30 + 1e-6, 15)]
            for s, l in L.wesad_labels().items()}


L.TRACK["physio"] = L2.physio; L.TEST["wesadabu30"] = abu30; T.SIG["physio"] = "physio"
T.PAIRS["N>W Abu"] = ("physio", "physio", "wesadw", "wesadabu30")
if __name__ == "__main__":
    if sys.argv[1] == "data":
        for f in sorted(os.listdir("cache/zp2/physio")):
            z = np.load(f"cache/zp2/physio/{f}"); s = z["seg"]
            B.save("physio", f[:-4], [(z["hr"][s == i], z["dv"][s == i], z["good"][s == i], B.skin4(z["eda"][s == i].astype(float))) for i in np.unique(s)])
    elif sys.argv[1] == "count":
        w = abu30(); y = np.array([q[2] for v in w.values() for q in v]); tr = L2.physio()
        print(f"WESAD test windows {len(y)} (TSST {int(y.sum())}, rest {int((y == 0).sum())}), people {len(w)} | paper: 2887 windows, 644 TSST, 15 people")
        print(f"PhysioNet training people {len(tr)}, labelled seconds stress {sum(b - a for t in tr.values() for a, b, v in t if v):.0f}, rest {sum(b - a for t in tr.values() for a, b, v in t if not v):.0f}")
    else:
        T.run("N>W Abu")
