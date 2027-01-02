"""Selectors for the integer receiver: six classifiers, trained in floating point on the integer features of rx.py, then rounded to 16-bit weights; everything below uses the rounded ones, exactly as rx.h computes them. Order: simple, any, check, more, after round one (simple stage), after round one (attempt)."""
import sys; from pathlib import Path; HD = Path(__file__).resolve().parent; sys.path[:0] = [str(HD), str(HD.parent)]; import numpy as np, torch; from selector import fit
TAB = np.round(np.tanh(np.arange(130) / 32) * 4096).astype(np.int64)
def inputs(d):
    n, k = len(d['ok']), 4; f1 = d['f1']; R = np.repeat(f1[:, None], k, 1); p = lambda X: np.concatenate([X, np.zeros((*X.shape[:-1], 13 - X.shape[-1]), X.dtype)], -1); return [p(f1), p(f1), p(d['f2']), p(np.concatenate([R[:, :, :7], d['f2']], 2)), p(np.c_[f1, d['fd0']]), p(np.concatenate([d['f2'], d['fd']], 2))]
NI = (8, 8, 6, 13, 13, 11)
def train(d, H, seed=0):
    ok = d['ok']; X = inputs(d); fail = ~ok[:, 1:]; later = np.stack([ok[:, i + 2:].any(1) if i < 3 else np.zeros(len(ok), bool) for i in range(4)], 1); use = fail.copy(); use[:, -1] = False
    T = [(X[0], ok[:, 0]), (X[1], ok[:, 1:].any(1)), (X[2].reshape(-1, 13), ok[:, 1:].ravel()), (X[3][use], later[use]), (X[4], ok[:, 0]), (X[5].reshape(-1, 13), ok[:, 1:].ravel())]; o = dict(H=H, W1=[], B1=[], W2=[], B2=[])
    for (x, y), ni in zip(T, NI):
        x = x[:, :ni].astype(np.float32); m, s = x.mean(0), x.std(0) + 1e-6; f = fit(x, y, H, seed); L = [l for l in (f.net if H else [f.net]) if hasattr(l, 'weight')]; w = L[0].weight.detach().numpy() / s; b = L[0].bias.detach().numpy() - w @ m; q = np.clip(np.round(w * 65536), -32767, 32767); q = np.concatenate([q, np.zeros((len(q), 13 - ni))], 1); o['W1'].append(q); o['B1'].append(np.round(b * 65536 + ((w * 65536)[:, :ni] - q[:, :ni]) @ m))
        o['W2'].append(np.clip(np.round(L[1].weight.detach().numpy()[0] * 4096), -32767, 32767) if H else np.zeros(1)); o['B2'].append(np.round(L[1].bias.item() * 4096 * 4096) if H else 0)
    return {k: v if k == 'H' else np.array(v).astype(np.int64) for k, v in o.items()}
def judge(o, i, X):
    s = X.reshape(-1, 13).astype(np.int64) @ o['W1'][i].T + o['B1'][i]; assert abs(s).max() < 2 ** 31
    if not o['H']: return s[:, 0].reshape(X.shape[:-1])
    a = abs(s) >> 8; j = np.minimum(a, 1022) >> 3; t = np.where(a >= 1023, 4096, TAB[j] + ((a & 7) * (TAB[j + 1] - TAB[j]) >> 3)); v = (np.where(s < 0, -t, t) * o['W2'][i]).sum(1) + o['B2'][i]; assert abs(v).max() < 2 ** 31; return v.reshape(X.shape[:-1])
def scores(o, d): return [judge(o, i, x) for i, x in enumerate(inputs(d))]
def run(s, ok, t):
    """follows receive() of rx.h -> correct, and per block the number of first rounds, full decodings, joint attempts, judgements"""
    p1, pany, pc, pm, q0, qd = s; n = len(ok); f = p1 >= t[0]; full = f & (q0 >= t[4]); good = full & ok[:, 0]; r1, r3, at, ju = f.astype(int), full.astype(int), np.zeros(n, int), 1 + f; ju = ju + ~good; live = ~good & (pany >= t[1])
    for i in range(4):
        at += live; ju += live; rd = live & (pc[:, i] >= t[2]); r1 += rd; ju += rd; fl = rd & (qd[:, i] >= t[5]); r3 += fl; w = fl & ok[:, i + 1]; good |= w; live = live & ~w
        if i < 3: ju += live; live = live & (pm[:, i] >= t[3])
    return good, r1, r3, at, ju
def cycles(r, C, sel):
    """C: measured cycles of simple, feat1, judge, round1, peek, rounds 2 and 3, joint attempt, load + feat2 (without a selector only the loading, charged in full)"""
    g, r1, r3, at, ju = r; return C[0] + r1 * C[3] + r3 * C[5] + at * (C[6] + C[7]) + sel * (C[1] + ju * C[2] + r1 * C[4])
def curve(s, ok, C, MU=(30e6, 60e6, 100e6, 150e6, 220e6, 320e6, 450e6, 650e6, 1000e6, 2000e6)):
    """thresholds for each price MU (cycles that one lost block is worth): least mean of cycles + MU * lost, coordinate search over quantiles, started from the neighbouring price, up and down once"""
    q = np.r_[.001, .002, .004, .007, .01, .015, .02, .03, .04, .05, .065, .08, .1, .12, .14, .16, .18, .2, .225, .25, .275, .3, .33, .36, .4, .45, .5, .6]; lo = -2 ** 31; G = [np.r_[lo, np.quantile(v, q).astype(np.int64)] for v in s]; T = {}; t = [lo] * 6
    for mu in (*MU[::-1], *MU):
        f = lambda u: (lambda r: cycles(r, C, 1).mean() + mu * (1 - r[0].mean()))(run(s, ok, u)); c = [t] + ([T[mu]] if mu in T else []); v = [f(u) for u in c]; b, t = min(v), c[int(np.argmin(v))]
        while True:
            b0 = b
            for i in range(6):
                for g in G[i]:
                    u = t[:i] + [int(g)] + t[i + 1:]; w = f(u)
                    if w < b - 1e-6: b, t = w, u
            if b > b0 * .9999: break
        T[mu] = t
    return [T[m] for m in MU]

