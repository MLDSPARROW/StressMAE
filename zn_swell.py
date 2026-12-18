"""check only: do our SWELL sessions carry the right condition, and do heart rate and skin level agree with the dataset authors' own table? No model is used."""
import csv, glob, re, os, collections
import numpy as np
T = collections.defaultdict(list); n = 0
for r in csv.DictReader(open("data_new/swell/171299.txt", encoding="utf-8", errors="replace"), delimiter="\t"):
    n += 1; f = lambda k: float(r[k]) if r[k] not in ("", "999", "NaN", "nan", "#N/A") else np.nan
    try: T[int(re.sub(r"\D", "", r["PP"])), r["Blok"], r["Condition"]].append((f("HR"), f("SCL"), f("Stress")))
    except ValueError as x: print(x, r["HR"], r["SCL"]); break
print(n, "rows; block/condition pairs:", collections.Counter((b, c) for _, b, c in T))
O = []
for p in range(1, 26):
    f = f"cache/zp/swell/pp{p}.npz"
    if not os.path.exists(f): continue
    z = np.load(f); g = np.repeat(z["seg"], 20); h = [np.median(z["hr"][:len(g)][g == i]) for i in range(3)]; s = [z["S"][2][:len(g)][g == i].mean() for i in range(3)]
    t = {b: (c, *np.nanmean(np.array(v), 0).round(2)) for (q, b, c), v in sorted(T.items()) if q == p}; print(p, "ours heart", np.round(h, 1), "skin z", np.round(s, 2), "| authors (block: condition, heart, skin, rated stress)", t); O.append((h, s))
h = np.array([o[0] for o in O]); s = np.array([o[1] for o in O]); print("ours, mean per session: heart", h.mean(0).round(2), "skin z", s.mean(0).round(3))
for c in sorted({c for _, _, c in T}): v = [np.nanmean(np.array(x), 0) for (q, b, k), x in T.items() if k == c]; print("authors, condition", c, "heart/skin/rated stress, mean over people", np.nanmean(np.array(v), 0).round(2))
