#!/usr/bin/env python3
"""Wait for both SWELL-KW downloads, fetch the missing files again, then build the dataset and print the window counts. No score is computed here.
While it runs it asks Windows not to fall asleep by itself (ends with this program, no setting is changed)."""
import ctypes, json, os, re, subprocess, sys, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001); PY = sys.executable
F = [f["dataFile"]["filename"] for f in json.load(open("data_new/swell/files.json", encoding="utf-8"))["data"] if "Mobi" in (f.get("directoryLabel") or "") and f["dataFile"]["filename"].endswith(".S00")]


def missing():
    M = []
    for n in F:
        pp, c = re.findall(r"pp(\d+)_.*c(\d)", n)[0]
        if not os.path.exists(f"cache/swell100/pp{pp}_c{c}{'_cont' if 'cont' in n else ''}.npz"): M.append(n)
    return M


done = lambda f: os.path.exists(f) and open(f, encoding="utf-8", errors="replace").read().rstrip().endswith("done")
while not (done("data_new/swell/fetch_log.txt") and done("data_new/swell/fetch_log_b.txt")): time.sleep(15)
for k in range(3):
    if not missing(): break
    print("fetch again:", missing(), flush=True)
    with open(f"data_new/swell/fetch_log_again{k}.txt", "w") as h: subprocess.run([PY, "swell_fetch.py"], stdout=h, stderr=h)
M = missing(); print("files", len(F), "missing", M, flush=True)
if M: sys.exit(1)
for a in (["zp_data.py", "swell"], ["zp_labels.py"]): subprocess.run([PY, *a])
