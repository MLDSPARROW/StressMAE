#!/usr/bin/env python3
"""SWELL-KW (DANS, doi 10.17026/dans-x55-69zp, CC BY-NC-SA): fetch the raw heart/skin files one by one, keep ECG and skin at 100 Hz, delete the raw file.
Reader follows tms_read.m / myDoReadData.m of the dataset (Poly5 2.04, channel 7 = skin, channel 8 = heart)."""
import hashlib, json, os, re, subprocess, sys, time
import numpy as np
from scipy.signal import butter, filtfilt, resample_poly, sosfiltfilt
OUT, TMP = "cache/swell100", "data_new/swell/tmp_b.S00"


def read(path):
    b = np.memmap(path, np.uint8, "r"); i16 = lambda p, n=1: np.frombuffer(b[p:p + 2 * n].tobytes(), "<i2"); ver = int(i16(32)[0])
    if ver != 204: raise ValueError(f"version {ver}")
    fs, ns = int(i16(115)[0]), int(i16(120)[0]); p = 34 + 81 + 2 + 2 + 1 + 2 + 4 + 4 + 14; nb = int(np.frombuffer(b[p:p + 4].tobytes(), "<i4")[0]); sd = int(np.frombuffer(b[p + 6:p + 8].tobytes(), "<u2")[0])
    names = []; cal = []
    for g in range(ns):
        q = 218 + g * 136; names.append(bytes(b[q + 1:q + 1 + int(b[q])]).decode("latin1")); cal.append(np.frombuffer(b[q + 56:q + 72].tobytes(), "<f4"))
    h = 218 + ns * 136; nb = min(nb, (len(b) - h) // (86 + sd)); A = np.asarray(b[h:h + nb * (86 + sd)]).reshape(nb, 86 + sd); bt = np.frombuffer(A[0, 8:22].tobytes(), "<i2").tolist(); n32 = ns // 2
    D = np.frombuffer(A[:, 86:].tobytes(), "<f4").reshape(-1, n32).astype(np.float64)
    for c in range(n32):
        lo, hi, al, ah = cal[2 * c]; 
        if ah != al: D[:, c] = (D[:, c] - al) / (ah - al) * (hi - lo) + lo
    return D, fs, names[::2], bt


def to100(x, fs):
    x = np.nan_to_num(x); g = np.gcd(100, fs); return resample_poly(x, 100 // g, fs // g, padtype="line")


if __name__ == "__main__":
    F = [f["dataFile"] for f in json.load(open("data_new/swell/files.json", encoding="utf-8"))["data"] if "Mobi" in (f.get("directoryLabel") or "") and f["dataFile"]["filename"].endswith(".S00")]
    for q in sorted(F, key=lambda q: [int(x) for x in re.findall(r"pp(\d+)_.*_?-?c(\d)", q["filename"])[0]])[::-1]:
        pp, c = re.findall(r"pp(\d+)_.*c(\d)", q["filename"])[0]; out = f"{OUT}/pp{pp}_c{c}{'_cont' if 'cont' in q['filename'] else ''}.npz"
        if os.path.exists(out): continue
        for k in range(4):
            subprocess.run(["curl", "-s", "-L", "--max-time", "900", "-o", TMP, f"https://ssh.datastations.nl/api/access/datafile/{q['id']}"]); ok = os.path.exists(TMP) and os.path.getsize(TMP) == q["filesize"]
            if ok: break
            time.sleep(20)
        if not ok: print("FAILED", q["filename"], flush=True); continue
        try:
            sha = hashlib.sha1(open(TMP, "rb").read()).hexdigest(); want = q.get("md5") or q["checksum"]["value"]; D, fs, names, bt = read(TMP); b, a = butter(3, 0.5 / 50, btype="high")
            e, s = to100(D[:, 7], fs), to100(D[:, 6], fs); sos = butter(4, 1 / 50, output="sos"); np.savez_compressed(out, ecg=filtfilt(b, a, e).astype(np.float32), eda=sosfiltfilt(sos, s).astype(np.float32), start=np.array(bt))
            print(time.strftime("%H:%M"), q["filename"], "sha1 ok" if sha == want else "SHA1 DIFFERENT", fs, "Hz", round(len(e) / 6000, 1), "min", bt, names, "sd", np.round([e.std(), s.std()], 4), "mean skin", round(float(s.mean()), 3), flush=True); del D
        except Exception as x: print("ERROR", q["filename"], repr(x), flush=True)
    if os.path.exists(TMP): os.remove(TMP)
    print("done", flush=True)
