#!/usr/bin/env python3
"""New architecture (17 Dec): StressMAE on body signals. One heart token (rate, beat-to-beat change) and one skin token per 5 s, signals at 4 Hz,
2 min context, long hidden pieces, whole-sensor hiding. Trained on unlabelled people; labels from WESAD only. DEVELOPMENT people only here.
  python zs3.py pretrain <tag> [--epochs 60 --dim 96 --layers 3 --ctx 24 --wesad-only]
  python zs3.py linear <tag>      logistic regression on the frozen representation (and on a random network of the same size)
  python zs3.py tune <tag> [--scratch]   end-to-end training on WESAD labels, 5 models averaged"""
import argparse, copy, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
import zs
from run_experiments import SUBJECTS, GROUPS, SEED, set_seed
RES = zs.RES; CH = 3                                      # channels: heart rate, beat-to-beat change, skin level


def load(names):
    D = {}
    for n in names:
        f = f"cache/zs3/{n}.npz"
        if os.path.exists(f):
            d = dict(np.load(f)); N = len(d["y"]); d["X"] = d["S"].reshape(CH, N, 20).transpose(1, 0, 2).astype(np.float32)           # (windows, sensors, 20)
            g = np.ones((N, 2), bool); g[:, 0] = d["ok"][0] & (d["q"] > 0.5); g[:, 1] = d["ok"][1]; d["g"] = g; D[n] = d
    return D


class SM2(nn.Module):
    """two tokens per 5 s: heart (rate + beat-to-beat change, 40 values) and skin (20 values)"""
    def __init__(self, dim=96, layers=3, ctx=24):
        super().__init__(); self.dim, self.C = dim, ctx; f = lambda n: nn.Sequential(nn.Linear(n, dim), nn.GELU(), nn.Linear(dim, dim)); self.h_in, self.s_in = f(40), f(20)
        self.pos = nn.Parameter(torch.randn(1, ctx, 1, dim) * 0.02); self.sen = nn.Parameter(torch.randn(1, 1, 2, dim) * 0.02); self.mask = nn.Parameter(torch.randn(1, 1, 2, dim) * 0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, 4, 2 * dim, dropout=0.1, batch_first=True, norm_first=True), layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False)
        for l in self.enc.layers: l.self_attn.dropout = 0.0                # attention dropout blocks the fast CPU kernel
        self.h_out, self.s_out = nn.Linear(dim, 40), nn.Linear(dim, 20)

    def forward(self, X, hide):
        """X (b, C, 3, 20), hide (b, C, 2) -> tokens (b, C, 2, dim)"""
        b = X.shape[0]; t = torch.stack([self.h_in(X[:, :, :2].flatten(2)), self.s_in(X[:, :, 2])], 2)
        t = torch.where(hide[..., None], self.mask.expand(b, self.C, 2, self.dim), t) + self.pos + self.sen
        return self.enc(t.reshape(b, 2 * self.C, self.dim)).view(b, self.C, 2, self.dim)

    def hide(self, b):
        """long hidden pieces per sensor (15-60 s), about half of the time; in 3 of 10 blocks one whole sensor is hidden"""
        C = self.C; h = np.zeros((b, C, 2), bool); t = np.arange(C)
        for c in (0, 1):
            todo = np.arange(b)
            while len(todo):
                l = np.random.randint(3, 13, len(todo)); s = np.floor(np.random.rand(len(todo)) * (C + l - 1)) - l + 1
                h[todo, :, c] |= (t >= s[:, None]) & (t < (s + l)[:, None]); todo = todo[h[todo, :, c].mean(1) < 0.5]
        r = np.random.rand(b); i, j = r < 0.15, (r >= 0.15) & (r < 0.3); h[i, :, 0] = True; h[i, :, 1] = False; h[j, :, 1] = True; h[j, :, 0] = False
        return torch.from_numpy(h)

    def loss(self, X, g):
        h = self.hide(len(X)); z = self(X, h | ~g); e = torch.stack([F.smooth_l1_loss(self.h_out(z[:, :, 0]), X[:, :, :2].flatten(2), reduction="none").mean(-1), F.smooth_l1_loss(self.s_out(z[:, :, 1]), X[:, :, 2], reduction="none").mean(-1)], -1)
        w = (h.float() + 0.1 * (~h).float()) * g.float(); m = (h & g).float(); return (e * w).sum() / w.sum(), ((e * m).sum((0, 1)) / m.sum((0, 1)).clamp(min=1)).detach()


def blocks(n, C, stride):
    s = list(range(0, max(n - C, 0) + 1, stride)); return s + ([n - C] if n > C and s[-1] != n - C else [])


def pad(d, C):
    """recordings shorter than the context are repeated at the end and marked as missing there"""
    n = len(d["y"])
    if n >= C: return d
    k = C - n; return {**d, "X": np.concatenate([d["X"], np.zeros((k, CH, 20), np.float32)]), "g": np.concatenate([d["g"], np.zeros((k, 2), bool)]), "y": np.concatenate([d["y"], -np.ones(k, d["y"].dtype)]), "n": n}


def pretrain(a):
    torch.set_num_threads(a.threads); set_seed(SEED); D = {k: pad(d, a.ctx) for k, d in load(SUBJECTS + ([] if a.wesad_only else zs.people("pretrain"))).items()}; m = SM2(a.dim, a.layers, a.ctx)
    idx = [(k, s) for k, d in D.items() if d["g"].any() for s in range(0, len(d["y"]) - a.ctx + 1, a.ctx // 2)]; spe = int(np.ceil(len(idx) / 128)); tot = a.epochs * spe
    print(f"{len(D)} recordings, {len(idx)} blocks, {sum(p.numel() for p in m.parameters())} parameters", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.05); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (2 * spe), 0.5 * (1 + np.cos(np.pi * s / tot))))
    for e in range(a.epochs):
        m.train(); t0 = time.time(); tl = []; o = np.random.permutation(len(idx))
        for q in range(0, len(o), 128):
            B = [(D[idx[i][0]], int(np.clip(idx[i][1] + np.random.randint(-a.ctx // 2, a.ctx // 2 + 1), 0, len(D[idx[i][0]]["y"]) - a.ctx))) for i in o[q:q + 128]]
            X = torch.from_numpy(np.stack([d["X"][s:s + a.ctx] for d, s in B])); g = torch.from_numpy(np.stack([d["g"][s:s + a.ctx] for d, s in B]))
            l, p = m.loss(X * (1 + 0.1 * torch.randn(len(B), 1, CH, 1)), g); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); tl.append([l.item(), *p.tolist()])
        if e % 5 == 4 or e == 0: print(f"{time.strftime('%H:%M:%S')} epoch {e + 1}/{a.epochs} loss {np.mean(tl, 0).round(3).tolist()} (total, heart, skin) {time.time() - t0:.0f} s", flush=True)
    torch.save({"m": m.state_dict(), "cfg": (a.dim, a.layers, a.ctx)}, f"{RES}/sm2_{a.tag}.pt")


def get(tag, cfg=None):
    if tag is None: return SM2(*cfg)
    c = torch.load(f"{RES}/sm2_{tag}.pt", weights_only=False); m = SM2(*c["cfg"]); m.load_state_dict(c["m"]); return m


@torch.no_grad()
def embed(m, d, stride=4):
    m.eval(); n = len(d["y"]); d = pad(d, m.C); N = len(d["y"]); S = blocks(N, m.C, stride); H = np.zeros((N, 2 * m.dim), np.float32); c = np.zeros((N, 1), np.float32)
    for q in range(0, len(S), 128):
        B = S[q:q + 128]; R = m(torch.from_numpy(np.stack([d["X"][s:s + m.C] for s in B])), torch.from_numpy(~np.stack([d["g"][s:s + m.C] for s in B]))).flatten(2).numpy()
        for s, r in zip(B, R): H[s:s + m.C] += r; c[s:s + m.C] += 1
    return (H / c)[:n]


def say(m):
    print(m, flush=True); open(f"{RES}/dev_log.txt", "a").write(m + "\n")


def row(n, P, T, extra=""):
    _, per, a = zs.table(T, P); f3 = lambda v: "/".join(f"{x:.3f}" for x in v); say(f"{n:52s} both {f3(a)} | study 1 {f3(per[0])} | study 2 {f3(per[-1])} {extra}")
    np.savez(f"{RES}/dev3_{''.join(c if c.isalnum() else '_' for c in n)}.npz", **P); return a[0]


def linear(a):
    torch.set_num_threads(a.threads); D, T = load(SUBJECTS), load(zs.people("dev")); cfg = torch.load(f"{RES}/sm2_{a.tag}.pt", weights_only=False)["cfg"]
    say(f"\n##### {time.strftime('%d %b %H:%M')} DEV people, new architecture {a.tag} {cfg}: logistic regression on the frozen representation. AUROC / macro F1 / balanced accuracy")
    for tag in (a.tag, None):
        set_seed(SEED); m = get(tag, cfg); H = {k: zs.zs(embed(m, d)) for q in (D, T) for k, d in q.items()}; k = {s: D[s]["y"] >= 0 for s in D}; y = np.concatenate([D[s]["y"][k[s]] for s in D]); X = np.concatenate([H[s][k[s]] for s in D])
        for C in (1e-4, 1e-3, 1e-2):
            f = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(X, y); row(f"SM2 {tag or 'random network ' + a.tag}, linear C{C}", {s: f.predict_proba(H[s])[:, 1] for s in T}, T)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("tag"); ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--dim", type=int, default=96); ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=24); ap.add_argument("--wesad-only", action="store_true"); ap.add_argument("--threads", type=int, default=7); ap.add_argument("--scratch", action="store_true"); a = ap.parse_args()
    {"pretrain": pretrain, "linear": linear}[a.mode](a)
