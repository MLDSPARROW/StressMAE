#!/usr/bin/env python3
"""Labels and test windows of every dataset, copied from the papers we compare with.   python zp_labels.py  -> counts only, no scores
A track = list of (start s, end s, label) in the person's own recording (sessions joined). A test window = (start s, end s, label)."""
import csv, glob, os, pickle, re, zipfile
from xml.etree import ElementTree as E
import numpy as np
D = "data_new"; W = os.environ.get("WESAD_DIR", "../Old Code-for Thesis/WESAD/WESAD"); NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
SUBJECTS = [f"S{i}" for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17)]


def runs(l, fs):
    """label sequence -> track"""
    c = np.r_[0, np.where(np.diff(l))[0] + 1, len(l)]; return [(a / fs, b / fs, int(l[a])) for a, b in zip(c[:-1], c[1:])]


def wesad_labels():
    if not os.path.exists("cache/zp/wesad_labels.npz"):
        o = {}
        for s in SUBJECTS:
            with open(f"{W}/{s}/{s}.pkl", "rb") as f: o[s] = np.asarray(pickle.load(f, encoding="latin1")["label"]).ravel()[::175].astype(np.int8)      # 700 -> 4 Hz
        np.savez_compressed("cache/zp/wesad_labels.npz", **o)
    return dict(np.load("cache/zp/wesad_labels.npz"))


def wesad(rest=(1, 3)): return {s: [(a, b, int(v == 2)) for a, b, v in runs(l, 4) if v in (2, *rest)] for s, l in wesad_labels().items()}


def slide(track, win, step, purity, whole=None):
    """windows over the recording; kept if at least `purity` of the window has one label; time without label counts as another class"""
    end = max(b for _, b, _ in track) if whole is None else whole; o = []
    for s in np.arange(0, end - win + 1e-6, step):
        c = [sum(max(0, min(b, s + win) - max(a, s)) for a, b, v in track if v == k) / win for k in (0, 1)]; k = int(c[1] > c[0])
        if c[k] >= purity - 1e-9: o.append((s, s + win, k))
    return o


def tp_wesad(win, step):
    """TimePatch-SSL: the labelled parts (1, 2, 3) are joined, then cut; kept if the stress share is <= 0.2 or >= 0.8"""
    O = {}
    for s, l in wesad_labels().items():
        ix = np.where(np.isin(l, (1, 2, 3)))[0]; y = (l[ix] == 2).astype(float); o = []
        for i in range(0, len(ix) - win * 4 + 1, step * 4):
            r = y[i:i + win * 4].mean()
            if r <= 0.2 or r >= 0.8: o.append((ix[i:i + win * 4] / 4, None, int(r >= 0.8)))
        O[s] = o
    return O


def tp_stresspredict(win):
    """the very windows shared by TimePatch-SSL, placed in time by their skin and temperature signals"""
    f = f"cache/zp/sp_windows_{win}.npz"
    if not os.path.exists(f):
        z = np.load(f"{D}/timepatch/stress_predict_{win}s.npz"); P = z["participants"]; L = win * 4; R = {}
        for p in np.unique(P):
            X = z["X"][P == p].astype(float); rd = lambda s: np.array(open(f"{D}/stress_predict/Raw_data/{p}/{s}.csv").read().split()[2:], float); e, t = rd("EDA"), rd("TEMP"); n = min(len(e), len(t)); S = 0
            for raw, c in ((e[:n], 1), (t[:n], 2)):
                V = np.lib.stride_tricks.sliding_window_view(raw, L); x = X[:, :, c]; u = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9); S = S + (V @ u.T) / L / (V.std(1) + 1e-9)[:, None]
            y, pos = z["y"][P == p], S.argmax(0); st = win * 2                          # windows start every win / 2 s, so every window must share the phase of at least 3 others of its class
            for k in (0, 1):
                i = np.where(y == k)[0]; ph = pos[i] % st; g0 = 0 if k == 0 else int(pos[y == 0].max()); ok = [q for q in range(st) if (np.minimum((ph - q) % st, (q - ph) % st) <= 2).sum() >= 4]; bad = i[~np.isin(ph, ok) | (pos[i] < g0)]; g = np.isin(np.arange(len(S)) % st, ok); g[int(4 * pos[i][np.isin(ph, ok)].max() / 4) + 4 * win:] = False; g[:g0] = False
                for j in bad: pos[j] = int(np.where(g, S[:, j], -9).argmax())
            R[p] = np.c_[pos / 4, y, S[pos, np.arange(len(pos))] / 2]
        np.savez(f, **R)
    return {p: [(a, a + win, int(y)) for a, y, _ in r] for p, r in np.load(f).items()}


def sp_track(win=30):
    """training labels for Stress-Predict = the time covered by those windows"""
    O = {}
    for p, w in tp_stresspredict(win).items():
        l = -np.ones(4 * 4000, int)
        for a, b, y in w: l[round(a * 4):round(b * 4)] = y
        O[p] = [(a, b, v) for a, b, v in runs(l, 4) if v >= 0]
    return O


def sp_log_track():
    """Kwon 2026: time log; stress = Stroop, interview; rest = baseline and all relax parts; hyperventilation and questionnaire left out"""
    z = zipfile.ZipFile(f"{D}/stress_predict/Processed_data/Time_logs.xlsx"); ss = ["".join(t.text or "" for t in si.iter(NS + "t")) for si in E.fromstring(z.read("xl/sharedStrings.xml"))]; O = {}
    for r in list(E.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(NS + "row"))[2:]:
        c = {re.match("[A-Z]+", c.get("r")).group(): (ss[int(c.find(NS + "v").text)] if c.get("t") == "s" else c.find(NS + "v").text) for c in r if c.find(NS + "v") is not None}; p = c.get("A", "").strip()
        if not re.fullmatch(r"S\d\d", p) or "Z" not in c: continue
        day = (float(c["Z"]) - 25569) * 86400; t0 = float(open(f"{D}/stress_predict/Raw_data/{p}/EDA.csv").readline()); n = sum(1 for _ in open(f"{D}/stress_predict/Raw_data/{p}/EDA.csv")) / 4; h = lambda k: (float(c[k]) + (0.5 if float(c[k]) < 0.3 else 0)) * 86400 + day - t0
        tr = [(h(a), h(b), y) for a, b, y in (("G", "H", 0), ("I", "J", 1), ("K", "L", 0), ("M", "N", 1), ("O", "P", 0), ("S", "T", 0), ("W", "X", 0)) if a in c and b in c]; off = [o for o in (0, 3600, -3600) if tr[0][0] - o > -900 and tr[-1][1] - o < n + 900]
        O[p] = [(max(0, a - off[0]), min(n, b - off[0]), y) for a, b, y in tr if min(n, b - off[0]) > max(0, a - off[0])] if off else []
    return O


def campanella():
    """thesis text: 3 rest, 10 stress, 2 rest, 5 stress, 2 rest, 3 stress, 2 rest, stress until 5 min before the end, 2 rest, 1 stress, 2 rest (minutes)"""
    O = {}
    for d in sorted(glob.glob(f"{D}/campanella/x/Subjects/subject_*")):
        n = (sum(1 for _ in open(f"{d}/EDA.csv"))) / 4; m = [0, 3, 13, 15, 20, 22, 25, 27]; t = [60 * x for x in m] + [n - 300, n - 180, n - 120, n]; O[os.path.basename(d)] = [(a, b, i % 2) for i, (a, b) in enumerate(zip(t[:-1], t[1:]))]
    return O


def affective():
    """rated stress during the drive, above 0.75 = stress (thesis text); no label in the rest parts"""
    B = f"{D}/affective_road/x/AffectiveROAD_Data/Database"; A = {r["Drive-id"]: int(r["Z_Start"]) for r in DR(f"{B}/E4/Annot_E4_Right.csv")}; S = {r["Drive_id"]: int(r["Z_Start"]) for r in DR(f"{B}/Subj_metric/Annot_Subjective_metric.csv")}; O = {}
    for k in A:
        v = np.array([float(x) for x in open(f"{B}/Subj_metric/SM_{k}.csv").read().split()[1:] if x not in ("NA", "NaN")]); off = (A[k] - S[k]) / 4; O[k] = [(a + off, b + off, y) for a, b, y in runs((v > 0.75).astype(int), 4) if b + off > 0]
    return O


def DR(f):
    """first column of every name only (the header repeats names)"""
    R = list(csv.reader(open(f))); h = R[0]; return [{k: r[h.index(k)] for k in dict.fromkeys(h)} for r in R[1:] if r]


def sessions(ds, lab, skip=0):
    """a whole session has one label (exam, SWELL-KW); skip = seconds left out at the start of each session"""
    O = {}
    for f in sorted(glob.glob(f"cache/zp/{ds}/*.npz")):
        g = np.load(f)["seg"]; O[os.path.basename(f)[:-4]] = [(5 * np.where(g == i)[0][0] + skip, 5 * (np.where(g == i)[0][-1] + 1), y) for i, y in enumerate(lab)]
    return O


def in_sessions(tr, win, step): return {k: [(s, s + win, y) for a, b, y in t for s in np.arange(a, b - win + 1e-6, step)] for k, t in tr.items()}


TRACK = {"wesad": wesad, "sp": sp_track, "splog": sp_log_track, "campanella": campanella, "affective": affective, "swell": lambda: sessions("swell", (0, 1, 1), 480), "exam": lambda: sessions("exam", (0, 1))}
TEST = {"sp60": lambda: tp_stresspredict(60), "sp30": lambda: tp_stresspredict(30), "wesad60": lambda: tp_wesad(60, 30), "wesad30": lambda: tp_wesad(30, 15),
        "spkwon": lambda: {k: slide(t, 64, 32, 0.9) for k, t in sp_log_track().items() if t}, "wesadkwon": lambda: {k: slide(t, 64, 32, 0.9) for k, t in wesad((1, 4)).items()},
        "campanella45": lambda: {k: slide(t, 45, 11.25, 0.7) for k, t in campanella().items()}, "wesad45": lambda: {k: slide(t, 45, 11.25, 0.7) for k, t in wesad((1,)).items()}, "affective45": lambda: {k: slide(t, 45, 11.25, 0.7) for k, t in affective().items()},
        "swell60": lambda: in_sessions(TRACK["swell"](), 60, 60), "swell15": lambda: in_sessions(sessions("swell", (0, 1, 1)), 15, 7.5), "wesad60ecg": lambda: {k: slide(t, 60, 60, 1.0) for k, t in wesad((1, 3)).items()}, "exam60": lambda: in_sessions(TRACK["exam"](), 60, 60)}
PAPER = {"sp60": "1616 (662/954)", "sp30": "3382 (1369/2013)", "wesad60": "1060 (746/314), their shared file 1083 (762/321)", "wesad30": "2188 (1532/656)", "spkwon": "2846 (1894/952)", "wesadkwon": "1133 (846/287)", "swell15": "21574 (8405/13169), 22 people"}

if __name__ == "__main__":
    for k, f in TEST.items():
        try: w = f()
        except Exception as x: print(k, "not ready:", repr(x)[:90]); continue
        y = np.array([q[2] for v in w.values() for q in v]); both = sum(len({q[2] for q in v}) == 2 for v in w.values()); print(f"{k:13s} people {len(w)} (both classes {both}), windows {len(y)} ({(y == 0).sum()}/{(y == 1).sum()}) | paper: {PAPER.get(k, '-')}")
    z = np.load("cache/zp/sp_windows_60.npz"); print("match quality of the placed windows: lowest", round(min(v[:, 2].min() for v in z.values()), 3), "median", round(float(np.median(np.concatenate([v[:, 2] for v in z.values()]))), 3))
