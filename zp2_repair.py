#!/usr/bin/env python3
"""The four AffectiveROAD pairs again with the data and labels the published paper really used (rule: results/zs/prereg_pairs_repair.txt). Method unchanged: zp_test.run.
  python zp2_repair.py data | run"""
import os, sys
import numpy as np
import zp_data as B, zp_labels as L, zp2_labels as L2, zp_test as T
L.TRACK["affleft"] = L2.affleft; L.TEST["affleft45"] = lambda: {k: L.slide(t, 45, 11.25, 0.7) for k, t in L2.affleft().items()}
T.PAIRS.update({"W>A left": ("wesad", "wesadw", "affleft", "affleft45"), "C>A left": ("campanella", "campanella", "affleft", "affleft45"), "A>W left": ("affleft", "affleft", "wesadw", "wesad45"), "A>C left": ("affleft", "affleft", "campanella", "campanella45")})
if sys.argv[1] == "data":
    for f in sorted(os.listdir("cache/zp2/affleft")):
        z = np.load(f"cache/zp2/affleft/{f}"); s = z["seg"]; B.save("affleft", f[:-4], [(z["hr"][s == i], z["dv"][s == i], z["good"][s == i], B.skin4(z["eda"][s == i].astype(float))) for i in np.unique(s)])
else:
    for p in ("W>A left", "C>A left", "A>W left", "A>C left"): T.run(p)
