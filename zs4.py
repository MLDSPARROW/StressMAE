#!/usr/bin/env python3
"""Third architecture (17 Dec): StressMAE on body signals with separate channels for level, fast change and activity, and RELATIVE positions only
(the network cannot read the time in the session from a position code). Labels from WESAD only; DEVELOPMENT people only here.
  python zs4.py pretrain <tag> [--epochs 25 --dim 96 --layers 3 --ctx 24]
  python zs4.py linear <tag>"""
import argparse, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression
import zs
from zs3 import blocks, say, row as _row
from run_experiments import SUBJECTS, SEED, set_seed
RES = zs.RES; HEART, SKIN = (0, 1, 2, 3), (4, 5, 6); CH = 7; LEVEL = (0, 4)  # heart: level, beat change, fast change, activity; skin: level, fast change, activity
row = _row


def channels(S):
    """S = heart rate, beat change, skin level (4 Hz, per-person z-score) -> 7 channels, all label-free"""
    z = lambda v: np.clip((v - v.mean()) / (v.std() + 1e-6), -6, 6); o = []
    for x, slow, loc in ((S[0], 80, 60), (S[2], 40, 20)):
        f = x - uniform_filter1d(x, slow, mode="nearest"); act = np.log(np.sqrt(np.maximum(uniform_filter1d(f ** 2, loc, mode="nearest"), 0)) + 1e-3); s = np.quantile(np.abs(f), 0.9) + 1e-3
        o.append((x, np.clip(f / s, -6, 6), z(act)))
    (h, hf, ha), (g, gf, ga) = o; return np.stack([h, S[1], hf, ha, g, gf, ga]).astype(np.float32)


def load(names):
    D = {}
    for n in names:
        f = f"cache/zs3/{n}.npz"
        if os.path.exists(f):
            d = dict(np.load(f)); N = len(d["y"]); d["X"] = np.nan_to_num(channels(d["S"])).reshape(CH, N, 20).transpose(1, 0, 2)
            g = np.ones((N, 2), bool); g[:, 0] = d["ok"][0] & (d["q"] > 0.5); g[:, 1] = d["ok"][1]; d["g"] = g; D[n] = d
    return D


def pad(d, C):
    n = len(d["y"])
    if n >= C: return d
    k = C - n; return {**d, "X": np.concatenate([d["X"], np.zeros((k, CH, 20), np.float32)]), "g": np.concatenate([d["g"], np.zeros((k, 2), bool)]), "y": np.concatenate([d["y"], -np.ones(k, d["y"].dtype)])}


class Layer(nn.Module):
    def __init__(self, dim, heads, drop=0.1):
        super().__init__(); self.h = heads; self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim); self.qkv, self.o = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * dim, dim)); self.d = nn.Dropout(drop)

    def forward(self, x, bias):
        b, n, d = x.shape; q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.d(self.o(F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(b, n, d))); return x + self.d(self.ff(self.n2(x)))


class SM3(nn.Module):
    """two tokens per 5 s (heart 80 values, skin 60 values); attention knows only how far apart two tokens are and which sensors they come from"""
    def __init__(self, dim=96, layers=3, ctx=24, heads=4):
        super().__init__(); self.dim, self.C = dim, ctx; f = lambda n: nn.Sequential(nn.Linear(n, dim), nn.GELU(), nn.Linear(dim, dim)); self.h_in, self.s_in = f(80), f(60)
        self.sen = nn.Parameter(torch.randn(1, 1, 2, dim) * 0.02); self.mask = nn.Parameter(torch.randn(1, 1, 2, dim) * 0.02); self.enc = nn.ModuleList([Layer(dim, heads) for _ in range(layers)]); self.norm = nn.LayerNorm(dim)
        t = torch.arange(ctx).repeat_interleave(2); s = torch.arange(2).repeat(ctx); self.register_buffer("rel", (t[:, None] - t[None] + ctx - 1) + (2 * ctx - 1) * (2 * s[:, None] + s[None]), persistent=False)
        self.bias = nn.Parameter(torch.zeros(heads, 4 * (2 * ctx - 1))); self.h_out, self.s_out = nn.Linear(dim, 80), nn.Linear(dim, 60)

    def forward(self, X, hide):
        b = X.shape[0]; t = torch.stack([self.h_in(X[:, :, HEART].flatten(2)), self.s_in(X[:, :, SKIN].flatten(2))], 2)
        x = (torch.where(hide[..., None], self.mask.expand(b, self.C, 2, self.dim), t) + self.sen).reshape(b, 2 * self.C, self.dim); B = self.bias[:, self.rel][None]
        for l in self.enc: x = l(x, B)
        return self.norm(x).view(b, self.C, 2, self.dim)

    def hide(self, b):
        C = self.C; h = np.zeros((b, C, 2), bool); t = np.arange(C)
        for c in (0, 1):
            todo = np.arange(b)
            while len(todo):
                l = np.random.randint(2, 13, len(todo)); s = np.floor(np.random.rand(len(todo)) * (C + l - 1)) - l + 1
                h[todo, :, c] |= (t >= s[:, None]) & (t < (s + l)[:, None]); todo = todo[h[todo, :, c].mean(1) < 0.5]
        r = np.random.rand(b); i, j = r < 0.15, (r >= 0.15) & (r < 0.3); h[i, :, 0] = True; h[i, :, 1] = False; h[j, :, 1] = True; h[j, :, 0] = False
        return torch.from_numpy(h)

    def loss(self, X, g):
        h = self.hide(len(X)); z = self(X, h | ~g); L = lambda p, t: F.smooth_l1_loss(p, t.flatten(2), reduction="none")
        e = torch.stack([L(self.h_out(z[:, :, 0]), X[:, :, HEART]).mean(-1), L(self.s_out(z[:, :, 1]), X[:, :, SKIN]).mean(-1)], -1)
        w = (h.float() + 0.1 * (~h).float()) * g.float(); m = (h & g).float(); return (e * w).sum() / w.sum(), ((e * m).sum((0, 1)) / m.sum((0, 1)).clamp(min=1)).detach()


def pretrain(a):
    torch.set_num_threads(a.threads); set_seed(a.seed); D = {k: pad(d, a.ctx) for k, d in load(SUBJECTS + ([] if a.wesad_only else zs.people("pretrain"))).items()}; m = SM3(a.dim, a.layers, a.ctx)
    idx = [(k, s) for k, d in D.items() if d["g"].any() for s in range(0, len(d["y"]) - a.ctx + 1, max(a.ctx // 2, 12))]; spe = int(np.ceil(len(idx) / 128)); tot = a.epochs * spe
    print(f"{len(D)} recordings, {len(idx)} blocks, {sum(p.numel() for p in m.parameters())} parameters", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.05); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (2 * spe), 0.5 * (1 + np.cos(np.pi * s / tot))))
    for e in range(a.epochs):
        m.train(); t0 = time.time(); tl = []; o = np.random.permutation(len(idx))
        for q in range(0, len(o), 128):
            B = [(D[idx[i][0]], int(np.clip(idx[i][1] + np.random.randint(-a.ctx // 2, a.ctx // 2 + 1), 0, len(D[idx[i][0]]["y"]) - a.ctx))) for i in o[q:q + 128]]
            X = torch.from_numpy(np.stack([d["X"][s:s + a.ctx] for d, s in B])); g = torch.from_numpy(np.stack([d["g"][s:s + a.ctx] for d, s in B]))
            l, p = m.loss(X * (1 + 0.1 * torch.randn(len(B), 1, CH, 1)), g); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); tl.append([l.item(), *p.tolist()])
        if e % 5 == 4 or e == 0: print(f"{time.strftime('%H:%M:%S')} epoch {e + 1}/{a.epochs} loss {np.mean(tl, 0).round(3).tolist()} (total, heart, skin) {time.time() - t0:.0f} s", flush=True)
    torch.save({"m": m.state_dict(), "cfg": (a.dim, a.layers, a.ctx)}, f"{RES}/sm3_{a.tag}.pt")


def get(tag, cfg=None):
    if tag is None: return SM3(*cfg)
    c = torch.load(f"{RES}/sm3_{tag}.pt", weights_only=False); m = SM3(*c["cfg"]); m.load_state_dict(c["m"]); return m


def cfg_of(tag):
    return torch.load(f"{RES}/sm3_{tag}.pt", weights_only=False)["cfg"]


@torch.no_grad()
def embed(m, d, stride=4):
    m.eval(); n = len(d["y"]); d = pad(d, m.C); N = len(d["y"]); S = blocks(N, m.C, stride); H = np.zeros((N, 2 * m.dim), np.float32); c = np.zeros((N, 1), np.float32)
    for q in range(0, len(S), 128):
        B = S[q:q + 128]; R = m(torch.from_numpy(np.stack([d["X"][s:s + m.C] for s in B])), torch.from_numpy(~np.stack([d["g"][s:s + m.C] for s in B]))).flatten(2).numpy()
        for s, r in zip(B, R): H[s:s + m.C] += r; c[s:s + m.C] += 1
    return (H / c)[:n]


def simple(d, secs=(5, 30, 60, 120)):
    """the same 7 channels for the simple models: mean, SD and change of every channel over 5-120 s"""
    o = []
    for s in secs:
        k = max(1, round(s / 5))
        for c in range(CH):
            v = d["X"][:, c]; m = v.mean(1); u = uniform_filter1d(m, k, mode="nearest"); q = uniform_filter1d((v ** 2).mean(1), k, mode="nearest"); o += [u, np.sqrt(np.maximum(q - u ** 2, 0)), np.pad(m, (0, k), mode="edge")[k:] - np.pad(m, (k, 0), mode="edge")[:-k]]
    return zs.zs(np.stack(o, 1))


def linear(a):
    from zs3_wide import pool
    torch.set_num_threads(a.threads); D, T = load(SUBJECTS), load(zs.people("dev")); A = {**D, **T}; cfg = cfg_of(a.tag); k = {s: D[s]["y"] >= 0 for s in D}; y = np.concatenate([D[s]["y"][k[s]] for s in D]); W = {s: simple(d) for s, d in A.items()}
    say(f"\n##### {time.strftime('%d %b %H:%M')} DEV people, architecture 3 {a.tag} {cfg}: linear read-outs. AUROC / macro F1 / balanced accuracy")

    def fit(X, C):
        f = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(np.concatenate([X[s][k[s]] for s in D]), y); return {s: f.decision_function(X[s]) for s in T}
    sg = lambda *L: {s: 1 / (1 + np.exp(-sum(l[s] for l in L) / len(L))) for s in T}; LW = fit(W, 0.01); row("logistic regression, 7 channels 5-120 s", sg(LW), T)
    for tag in (a.tag, None):
        set_seed(SEED); m = get(tag, cfg); H = {s: embed(m, d) for s, d in A.items()}; n = "SM3 " + (tag or "random " + a.tag)
        for secs in ((5,), (5, 30, 60, 120)):
            R = {s: pool(H[s], secs) / np.sqrt(len(secs)) for s in A}; p = "pooled" if len(secs) > 1 else "plain"; LR = fit(R, 0.001); row(f"{n} {p} C0.001", sg(LR), T); row(f"{n} {p} C0.0001", sg(fit(R, 1e-4)), T)
            row(f"{n} {p} two paths alpha0.3", sg(fit({s: np.hstack([W[s], 0.3 * R[s]]) for s in A}, 0.01)), T); row(f"{n} {p} averaged with simple path", sg(LR, LW), T)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("tag"); ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--dim", type=int, default=96); ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=24); ap.add_argument("--wesad-only", action="store_true"); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--seed", type=int, default=SEED); a = ap.parse_args(); {"pretrain": pretrain, "linear": linear}[a.mode](a)
