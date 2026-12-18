#!/usr/bin/env python3
"""Zero-shot StressMAE: pre-train on many unlabelled people, fine-tune on WESAD labels, test on POPANE (results/zs/prereg_zero_shot.txt)
  python zs.py cache                          -> cache/zs/<rec>.npz (5 s windows: ECG, EDA at 4 Hz, 24 features, label)
  python zs.py pretrain <tag> [--wesad-only]  -> results/zs/enc_<tag>.pt
  python zs.py dev <tag>                      -> scores on the DEVELOPMENT people only, appended to results/zs/dev_log.txt"""
import argparse, copy, glob, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from run_experiments import SUBJECTS, GROUPS, SEED, WIN, set_seed, robust_norm, hrv_features

CACHE, RES, L = "cache/zs", "results/zs", 12                       # L = 12 windows of 5 s = 60 s
zs = lambda A: (A - A.mean(0)) / (A.std(0) + 1e-6)


# ------------------------------------------------------------------------------------------------ data
def build(a):
    name, sig, lab, stress, rest = a; n = sig.shape[1] // WIN; st = np.arange(n) * WIN; out = {"n": n}
    ok_e, ok_g = bool(np.isfinite(sig[0]).all()), bool(np.isfinite(sig[1]).all()); seg = lab[: n * WIN].reshape(n, WIN)
    E = robust_norm(sig[0, : n * WIN].reshape(n, WIN)).astype(np.float32) if ok_e else np.zeros((n, WIN), np.float32)
    g = np.clip((sig[1] - sig[1].mean()) / (sig[1].std() + 1e-8), -8, 8)[: n * WIN].reshape(n, WIN) if ok_g else np.zeros((n, WIN))
    tt = np.linspace(-1, 1, WIN); Fg = np.stack([g.mean(1), g.std(1), g.min(1), g.max(1), (g * tt).mean(1) / (tt ** 2).mean()], 1)   # = run_multi.feats
    Fe = hrv_features(E) if ok_e else np.zeros((n, 19)); pure = (seg == seg[:, :1]).all(1)
    y = np.where(pure & np.isin(seg[:, 0], stress), 1, np.where(pure & np.isin(seg[:, 0], rest), 0, -1))
    np.savez(f"{CACHE}/{name}.npz", E=E, G=g[:, 12::25].astype(np.float32), F=np.hstack([zs(Fe) * ok_e, zs(Fg) * ok_g]).astype(np.float32), y=y, ok=np.array([ok_e, ok_g]))
    return name


def cache():
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(CACHE, exist_ok=True); have = lambda n: os.path.exists(f"{CACHE}/{n}.npz")

    def jobs():
        for s in SUBJECTS:
            if not have(s):
                z = np.load(f"cache/multi/{s}.npz"); yield s, z["sig"][:2], z["lab"], (2,), (1, 3)
        for f in sorted(glob.glob("cache/popane/*.npz")):
            n = os.path.basename(f)[:-4]
            if not have(n):
                z = np.load(f); yield n, z["sig"][:2], z["lab"], (209,), (-1, 108, 308, 309)
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        print(sum(1 for _ in ex.map(build, jobs())), "recordings cached,", round((time.time() - t0) / 60, 1), "min")


def load(names):
    return {n: dict(np.load(f"{CACHE}/{n}.npz")) for n in names if os.path.exists(f"{CACHE}/{n}.npz")}


def people(role, study=None):
    P = json.load(open("data_new/popane/people.json"))
    return [k for k, p in P.items() if p["role"] == role and (role == "pretrain" or p["eval"]) and (study is None or k.startswith(study))]


# ------------------------------------------------------------------------------------------------ model
class Res(nn.Module):
    def __init__(self, d, dil):
        super().__init__(); self.c = nn.Sequential(nn.Conv1d(d, d, 5, padding=2 * dil, dilation=dil), nn.GELU(), nn.Conv1d(d, d, 1)); self.n = nn.GroupNorm(1, d)

    def forward(self, x):
        return x + self.c(self.n(x))


class ZMAE(nn.Module):
    """one ECG token and one EDA token per 5 s, 60 s context; targets are body measures, not raw samples"""
    def __init__(self, dim=128, layers=4):
        super().__init__(); self.dim = dim
        self.ecg = nn.Sequential(nn.Conv1d(1, 64, 15, stride=4, padding=7), nn.GELU(), Res(64, 1), Res(64, 3), Res(64, 9), nn.GELU()); self.ecg_out = nn.Linear(128, dim)
        self.eda = nn.Sequential(nn.Linear(20, dim), nn.GELU(), nn.Linear(dim, dim))
        self.pos = nn.Parameter(torch.randn(1, L, 1, dim) * 0.02); self.sen = nn.Parameter(torch.randn(1, 1, 2, dim) * 0.02); self.mask = nn.Parameter(torch.randn(1, 1, 2, dim) * 0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, 8, 2 * dim, dropout=0.1, batch_first=True, norm_first=True), layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False)
        self.t_ecg, self.t_eda = nn.Linear(dim, 19), nn.Linear(dim, 20)

    def forward(self, E, G, hide):
        """E (b, L, 500), G (b, L, 20), hide (b, L, 2) bool -> tokens (b, L, 2, dim)"""
        b = E.shape[0]; h = self.ecg(E.reshape(b * L, 1, WIN)); e = self.ecg_out(torch.cat([h.mean(2), h.std(2)], 1)).view(b, L, self.dim)
        t = torch.stack([e, self.eda(G)], 2); t = torch.where(hide[..., None], self.mask.expand(b, L, 2, self.dim), t) + self.pos + self.sen
        return self.enc(t.reshape(b, 2 * L, self.dim)).view(b, L, 2, self.dim)

    def loss(self, E, G, Fe, ok):
        b = E.shape[0]; hide = torch.rand(b, L, 2) < 0.5; r = torch.rand(b); hide[r < 0.15, :, 0] = True; hide[(r >= 0.15) & (r < 0.3), :, 1] = True
        bad = ~ok[:, None, :].expand(b, L, 2); z = self(E, G, hide | bad)
        err = torch.stack([((self.t_ecg(z[:, :, 0]) - Fe) ** 2).mean(-1), ((self.t_eda(z[:, :, 1]) - G) ** 2).mean(-1)], -1)
        w = (hide.float() + 0.25 * (~hide).float()) * (~bad).float(); m = (hide & ~bad).float()
        return (err * w).sum() / w.sum(), ((err * m).sum((0, 1)) / m.sum((0, 1)).clamp(min=1)).detach()


def blocks(n, stride):
    s = list(range(0, max(n - L, 0) + 1, stride))
    return s + ([n - L] if s[-1] != n - L else [])


def pretrain(a):
    torch.set_num_threads(a.threads); set_seed(SEED); names = SUBJECTS + ([] if a.wesad_only else [k for k in people("pretrain") if k.split("_")[0] in a.studies]); D = load(names)
    print(f"{len(D)} recordings, {sum(len(d['y']) for d in D.values()) * 5 / 3600:.0f} h", flush=True)
    idx = [(k, s) for k, d in D.items() for s in range(0, len(d["y"]) - L + 1, L)]; m = ZMAE(); ep = a.epochs; spe = int(np.ceil(len(idx) / 64)); tot = ep * spe
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=0.05); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (2 * spe), 0.5 * (1 + np.cos(np.pi * s / tot))))
    ck, e0 = f"{RES}/ckpt_{a.tag}_{ep}.pt", 0                        # saved after every epoch, so a power cut costs at most one epoch
    if os.path.exists(ck):
        c = torch.load(ck, weights_only=False); m.load_state_dict(c["m"]); opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"]); np.random.set_state(c["np"]); torch.set_rng_state(c["rng"]); e0 = c["e"]; print(f"continued after epoch {e0}", flush=True)
    for e in range(e0, ep):
        m.train(); t0 = time.time(); tl = []; order = np.random.permutation(len(idx))
        for q in range(0, len(idx), 64):
            B = [(D[idx[i][0]], min(max(idx[i][1] + np.random.randint(-L // 2, L // 2), 0), len(D[idx[i][0]]["y"]) - L)) for i in order[q:q + 64]]
            c = lambda k: torch.from_numpy(np.stack([d[k][s:s + L] for d, s in B])); loss, part = m.loss(c("E"), c("G"), c("F")[..., :19].clamp(-5, 5), torch.from_numpy(np.stack([d["ok"] for d, _ in B])))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); tl.append([loss.item(), *part.tolist()])
        print(f"{time.strftime('%H:%M:%S')} epoch {e + 1}/{ep} loss {np.mean(tl, 0).round(3).tolist()} (total, hidden ECG, hidden EDA) {time.time() - t0:.0f} s", flush=True)
        torch.save({"m": m.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "np": np.random.get_state(), "rng": torch.get_rng_state(), "e": e + 1}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
    torch.save(m.state_dict(), f"{RES}/enc_{a.tag}.pt"); os.remove(ck)


# ------------------------------------------------------------------------------------------------ fine-tuning on WESAD
class Clf(nn.Module):
    def __init__(self, enc):
        super().__init__(); self.enc = enc; self.head = nn.Sequential(nn.Linear(2 * enc.dim, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def rep(self, E, G, ok):
        return self.enc(E, G, ~ok[:, None, :].expand(E.shape[0], L, 2)).flatten(2)


@torch.no_grad()
def embed(m, d, stride=L // 2):
    """mean over overlapping 60 s blocks of the representation of each 5 s window"""
    m.eval(); n = len(d["y"]); S = blocks(n, stride); H = np.zeros((n, 2 * m.enc.dim), np.float32); c = np.zeros((n, 1), np.float32)
    for q in range(0, len(S), 64):
        B = S[q:q + 64]; g = lambda k: torch.from_numpy(np.stack([d[k][s:s + L] for s in B])); R = m.rep(g("E"), g("G"), torch.from_numpy(d["ok"])[None].expand(len(B), 2)).numpy()
        for s, r in zip(B, R):
            H[s:s + L] += r; c[s:s + L] += 1
    return H / c


def score_net(m, d, sn):
    H = embed(m, d); H = zs(H) if sn else H
    with torch.no_grad():
        return torch.sigmoid(m.head(torch.from_numpy(H))).numpy().ravel()


def fit(enc, D, train, val, lr, frozen, sn, epochs=20, patience=5):
    m = Clf(enc); par = list(m.head.parameters()) + ([] if frozen else list(m.enc.parameters())); opt = torch.optim.AdamW([{"params": m.head.parameters(), "lr": max(lr, 3e-4)}] + ([] if frozen else [{"params": m.enc.parameters(), "lr": lr}]), weight_decay=1e-4)
    y = np.concatenate([D[s]["y"] for s in train]); pw = torch.tensor((y == 0).sum() / (y == 1).sum(), dtype=torch.float32); best, state, bad = -1, None, 0
    idx = [(s, b) for s in train for b in blocks(len(D[s]["y"]), L // 2) if (D[s]["y"][b:b + L] >= 0).any()]
    for ep in range(epochs):
        st = {}
        for s in train:
            if sn or frozen:
                H = embed(m, D[s]); st[s] = (torch.from_numpy(H), torch.from_numpy(H.mean(0)), torch.from_numpy(H.std(0) + 1e-6))
        m.train(); m.enc.train(not frozen); order = np.random.permutation(len(idx))
        for q in range(0, len(idx), 32):
            B = [idx[i] for i in order[q:q + 32]]; Y = torch.from_numpy(np.stack([D[s]["y"][b:b + L] for s, b in B])).float()
            if frozen:
                h = torch.stack([st[s][0][b:b + L] for s, b in B])
            else:
                g = lambda k: torch.from_numpy(np.stack([D[s][k][b:b + L] for s, b in B])); h = m.rep(g("E"), g("G"), torch.from_numpy(np.stack([D[s]["ok"] for s, _ in B])))
            if sn:
                h = (h - torch.stack([st[s][1] for s, _ in B])[:, None]) / torch.stack([st[s][2] for s, _ in B])[:, None]
            o = m.head(h)[..., 0]; k = Y >= 0; loss = F.binary_cross_entropy_with_logits(o[k], Y[k], pos_weight=pw)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(par, 1.0); opt.step()
        f = np.mean([metrics(D[s]["y"], score_net(m, D[s], sn))[0] for s in val])
        if f > best + 1e-4:
            best, state, bad = f, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(state); return m, best


def metrics(y, p):
    k = y >= 0; y, p = y[k], p[k]; return np.array([roc_auc_score(y, p), f1_score(y, p > 0.5, average="macro"), balanced_accuracy_score(y, p > 0.5)])


# ------------------------------------------------------------------------------------------------ settings offered to each method (same number)
NET = {"fine-tune": (1e-4, False, False), "fine-tune SN": (1e-4, False, True), "frozen": (1e-3, True, False), "frozen SN": (1e-3, True, True)}
SCR = {"lr 1e-4": (1e-4, False, False), "lr 1e-4 SN": (1e-4, False, True), "lr 3e-4": (3e-4, False, False), "lr 3e-4 SN": (3e-4, False, True)}
FOR = {"5 s leaf2": (False, 2), "5 s leaf10": (False, 10), "60 s leaf2": (True, 2), "60 s leaf10": (True, 10)}

LOG = {"5 s C0.01": (False, 0.01), "5 s C1": (False, 1.0), "60 s C0.01": (True, 0.01), "60 s C1": (True, 1.0)}


def ctx(X, on):
    """the forest may also see the 60 s around the window: mean and SD of every feature"""
    if not on:
        return X
    w = np.stack([X[np.clip(np.arange(len(X)) + k, 0, len(X) - 1)] for k in range(-L // 2, L // 2 + 1)]); return np.hstack([X, w.mean(0), w.std(0)])


def forest_scores(cfg, D, T, linear=False):
    c, leaf = cfg; X = np.concatenate([ctx(D[s]["F"], c)[D[s]["y"] >= 0] for s in SUBJECTS]); y = np.concatenate([D[s]["y"][D[s]["y"] >= 0] for s in SUBJECTS])
    f = LogisticRegression(C=leaf, class_weight="balanced", max_iter=3000) if linear else RandomForestClassifier(300, min_samples_leaf=leaf, class_weight="balanced", n_jobs=-1, random_state=SEED)
    f.fit(X, y)
    return {k: f.predict_proba(ctx(d["F"], c))[:, 1] for k, d in T.items()}


def net_scores(cfg, D, T, tag):
    """5 models, each with one group of 3 WESAD people for early stopping; scores averaged"""
    lr, fro, sn = cfg; P = {k: 0 for k in T}; V = []
    for g in range(5):
        set_seed(SEED + g); enc = ZMAE()
        if tag:
            enc.load_state_dict(torch.load(f"{RES}/enc_{tag}.pt"))
        m, v = fit(enc, D, [s for s in SUBJECTS if s not in GROUPS[g]], list(GROUPS[g]), lr, fro, sn); V.append(v)
        for k, d in T.items():
            P[k] = P[k] + score_net(m, d, sn) / 5
    return P, float(np.mean(V))


def table(T, P):
    R = {k: metrics(T[k]["y"], P[k]) for k in T}; per = [np.mean([R[k] for k in R if k.startswith(s)], 0) for s in ("S1_", "S2_") if any(k.startswith(s) for k in R)]
    return R, per, np.mean(per, 0)


def dev(a):
    torch.set_num_threads(a.threads); D = load(SUBJECTS); T = load(people("dev")); log = open(f"{RES}/dev_log.txt", "a")

    def say(m):
        print(m, flush=True); log.write(m + "\n"); log.flush()
    say(f"\n##### {time.strftime('%d %b %H:%M')} DEVELOPMENT people only, {len(T)} recordings, models: {a.what}, encoder: {a.tag}. AUROC / macro F1 / balanced accuracy")
    f3 = lambda v: "/".join(f"{x:.3f}" for x in v); out = {}

    def row(n, P, extra=""):
        _, per, m = table(T, P); out[n] = float(m[0]); say(f"{n:34s} both {f3(m)} | study 1 {f3(per[0])} | study 2 {f3(per[-1])} {extra}"); np.savez(f"{RES}/dev_{n.replace(' ', '_').replace(',', '').replace('/', '')}.npz", **P)
    if "forest" in a.what:
        row("time in session only", {k: np.linspace(0, 1, len(d["y"])) for k, d in T.items()})
        for n, c in FOR.items():
            row(f"forest, {n}", forest_scores(c, D, T))
    if "logistic" in a.what:
        for n, c in LOG.items():
            row(f"logistic regression, {n}", forest_scores(c, D, T, True))
    for kind, S, tag in (("scratch", SCR, None), ("net", NET, a.tag)):
        if kind in a.what:
            for n, c in S.items():
                t0 = time.time(); P, v = net_scores(c, D, T, tag); row(f"{'StressMAE ' + tag if tag else 'no pre-training'}, {n}", P, f"| WESAD val AUROC {v:.3f}, {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("tag", nargs="?", default="v1"); ap.add_argument("--wesad-only", action="store_true"); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--studies", nargs="*", default=["S3", "S4", "S5", "S6"])
    ap.add_argument("--threads", type=int, default=6); ap.add_argument("--what", nargs="*", default=["forest", "scratch", "net"]); a = ap.parse_args(); os.makedirs(RES, exist_ok=True)
    {"cache": lambda a: cache(), "pretrain": pretrain, "dev": dev}[a.mode](a)
