#!/usr/bin/env python3
"""POPANE (Behnke et al. 2022, CC BY 4.0) for the zero-shot test.
  python pop_prepare.py people          -> data_new/popane/people.json (groups of the same person, dev/test/pre-train split)
  python pop_prepare.py convert S1 ...  -> cache/popane/S<k>_P<id>.npz: ECG, EDA, RESP, TEMP at 100 Hz + marker, not normalised"""
import json, os, re, sys, time, zipfile
from concurrent.futures import ProcessPoolExecutor
from xml.etree import ElementTree as E
import numpy as np

D, OUT = "data_new/popane", "cache/popane"; FS0, K = 1000, 10
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def sheet_rows():
    z = zipfile.ZipFile(f"{D}/metadata_R1.xlsx"); ss = ["".join(t.text or "" for t in si.iter(NS + "t")) for si in E.fromstring(z.read("xl/sharedStrings.xml"))]
    for i, s in enumerate(E.fromstring(z.read("xl/workbook.xml")).iter(NS + "sheet"), 1):
        rows = []
        for r in E.fromstring(z.read(f"xl/worksheets/sheet{i}.xml")).iter(NS + "row"):
            d = {}
            for c in r:
                v = c.find(NS + "v")
                if v is not None:
                    d[re.match("[A-Z]+", c.get("r")).group()] = ss[int(v.text)] if c.get("t") == "s" else v.text
            if d:
                rows.append(d)
        yield s.get("name"), rows


def people():
    P = {}
    for name, rows in sheet_rows():
        if not name.startswith("study"):
            continue
        h = next(i for i, d in enumerate(rows) if str(d.get("A", "")).strip() == "ID"); col = {str(v).strip().lower(): k for k, v in rows[h].items()}
        g = lambda d, k: str(d.get(col[k], "")) if k in col else ""
        for d in rows[h + 1:]:
            if not re.fullmatch(r"\d+(\.0)?", str(d.get("A", ""))):
                continue
            stim = [int(float(g(d, k))) for k in col if k.startswith("stimuli") and re.fullmatch(r"\d+(\.0)?", g(d, k))]
            P[f"S{name[-1]}_P{int(float(d['A']))}"] = dict(stim=stim, links=re.findall(r"S\d_P\d+", g(d, "participant in other studies")),
                                                           missing=g(d, "missing"), outlier=g(d, "snr outlier"), artefact=g(d, "artefacts"))
    up = {k: k for k in P}

    def root(a):
        while up[a] != a:
            a = up[a]
        return a
    unknown = 0
    for k, p in P.items():
        for l in p["links"]:
            if l in up:
                up[root(k)] = root(l)
            else:
                unknown += 1
    for k in P:
        P[k]["person"] = root(k)
    # split by PERSON, not by recording: everybody seen in study 1 or 2 is kept out of pre-training
    persons12 = sorted({p["person"] for k, p in P.items() if k[:2] in ("S1", "S2")}); rng = np.random.default_rng(42)
    dev = set(rng.permutation(persons12)[: len(persons12) // 3].tolist()); s12 = set(persons12)
    for k, p in P.items():
        study = k[:2]
        p["role"] = ("dev" if p["person"] in dev else "test") if study in ("S1", "S2") else ("excluded" if p["person"] in s12 else "pretrain")
        p["eval"] = study == "S1" or (study == "S2" and 209 in p["stim"])          # has the stressful speech
    json.dump(P, open(f"{D}/people.json", "w"), indent=0)
    print(len(P), "recordings,", len({p["person"] for p in P.values()}), "different people,", unknown, "links to unknown IDs")
    for s in "1234567":
        q = [p for k, p in P.items() if k[:2] == f"S{s}"]
        print(f"study {s}: {len(q)} recordings | " + ", ".join(f"{r} {sum(p['role'] == r for p in q)} (with speech stress {sum(p['role'] == r and p['eval'] for p in q)})" for r in ("dev", "test", "pretrain", "excluded") if any(p["role"] == r for p in q)),
              "| no EDA:", sum("EDA" in p["missing"] for p in q), "no ECG:", sum("ECG" in p["missing"] for p in q))


def one(a):
    import pandas as pd
    from scipy.signal import butter, filtfilt, sosfiltfilt
    path, member, out = a
    try:
        d = pd.read_csv(zipfile.ZipFile(path).open(member), comment="#", low_memory=False); d.columns = [str(c).strip().lower() for c in d.columns]
        n = len(d); gap = float(d["timestamp"].diff().max()); info = {}; S = np.full((4, (n + K - 1) // K), np.nan, np.float32)
        lp = lambda x, c: sosfiltfilt(butter(4, c / (FS0 / 2), output="sos"), x)[::K]                 # as cache_multi.down
        for c, names in enumerate((("ecg",), ("eda",), ("respiration", "resp"), ("temp", "temperature"))):
            q = next((x for x in names if x in d.columns), None)
            if q is None:
                continue
            x = pd.to_numeric(d[q], errors="coerce"); info[q] = float(x.isna().mean())
            if x.isna().mean() > 0.5 or x.std() < 1e-6:
                continue
            x = x.interpolate(limit_direction="both").to_numpy(np.float64)
            if c == 0:
                b, aa = butter(3, 0.5 / (FS0 / 2), btype="high"); y = lp(filtfilt(b, aa, x), 40)
            elif c == 2:
                y = lp(sosfiltfilt(butter(2, [0.05 / (FS0 / 2), 1.0 / (FS0 / 2)], btype="band", output="sos"), x), 2.0)
            else:
                y = lp(x, 1.0)
            S[c] = y
        lab = pd.to_numeric(d["marker"], errors="coerce").fillna(0).to_numpy()[::K].astype(np.int16)
        np.savez_compressed(out, sig=S, lab=lab)
        return f"{os.path.basename(out)[:-4]} {n / FS0 / 60:.1f} min, gap {gap:.3f} s, nan {({k: round(v, 3) for k, v in info.items() if v})}, markers {sorted(set(lab.tolist()) - {0})}"
    except Exception as e:
        return f"FAILED {member}: {e!r}"


def convert(studies):
    os.makedirs(OUT, exist_ok=True)
    for s in studies:
        path = f"{D}/{'Study1_sample.zip' if s == 'sample' else f'Study{s[1]}.zip'}"; jobs = []
        for m in zipfile.ZipFile(path).namelist():
            r = re.search(r"(S\d_P\d+)_All\.csv$", m)
            if r and not os.path.exists(f"{OUT}/{r.group(1)}.npz"):
                jobs.append((path, m, f"{OUT}/{r.group(1)}.npz"))
        t0 = time.time()
        with ProcessPoolExecutor(4) as ex:
            R = list(ex.map(one, jobs))
        print("\n".join(R)); print(f"=== {s}: {len(R)} recordings, {sum(r.startswith('FAILED') for r in R)} failed, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    people() if sys.argv[1] == "people" else convert(sys.argv[2:])
