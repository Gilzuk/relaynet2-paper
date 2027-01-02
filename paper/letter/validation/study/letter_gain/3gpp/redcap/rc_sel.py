"""Selector for the RedCap receiver: five yes-or-no classifiers (start decoding the simple stage; go on after CK iterations; do the joint attempt; start decoding it; go on after CK iterations), networks of H units or linear rules on integer features, rounded to 16-bit weights as in ../chip/rx_sel.py."""
import sys; from pathlib import Path; HD = Path(__file__).resolve().parent; sys.path[:0] = [str(HD), str(HD.parent), str(HD.parent / 'chip')]; import numpy as np; from rx_sel import TAB; import selector
CK, IT = 4, 20; NIN = 11; LO = -2 ** 31
def feats(d):
    b, u, w = d['b0'].astype(np.int64), d['bt'][:, :, 0].astype(np.int64), d['weak']; s, e, n = b[:, :, 0] - b[:, :, 1], b[:, :, 1] - b[:, :, 2], b[:, :, 2]; f1 = np.stack([s.sum(1) // 6, s.min(1), e.sum(1) // 6, e.max(1), n.sum(1) // 6, w[:, 0]], 1)
    r, h, g = u[:, :, 0] - n, u[:, :, 1] - n, u[:, :, 2] - n; f2 = np.stack([r.sum(1) // 6, r.max(1), h.sum(1) // 6, h.min(1), g.sum(1) // 6, abs(h - g).min(1), w[:, 1]], 1); bad = d['bad'][:, :, :CK].astype(np.int64); p = lambda *a: (lambda X: np.pad(X, ((0, 0), (0, NIN - X.shape[1]))))(np.concatenate(a, 1)); return [p(f1), p(f1, bad[:, 0]), p(f1), p(f2), p(f2, bad[:, 1])]
NI = (6, 6 + CK, 6, 7, 7 + CK)
def train(d, H, seed=0, steps=None):
    ok = d['ok']; o = dict(H=H, W1=[], B1=[], W2=[], B2=[])
    for x, y, ni in zip(feats(d), (ok[:, 0], ok[:, 0], ok[:, 1], ok[:, 1], ok[:, 1]), NI):
        x = x[:, :ni].astype(np.float32); m, s = x.mean(0), x.std(0) + 1e-6; f = selector.fit(x, y, H, seed, steps or (10000 if H else 4000)); L = [l for l in (f.net if H else [f.net]) if hasattr(l, 'weight')]; w = L[0].weight.detach().numpy() / s; b = L[0].bias.detach().numpy() - w @ m; q = np.clip(np.round(w * 65536), -32767, 32767); q = np.concatenate([q, np.zeros((len(q), NIN - ni))], 1); o['W1'].append(q); o['B1'].append(np.round(b * 65536 + ((w * 65536)[:, :ni] - q[:, :ni]) @ m))
        o['W2'].append(np.clip(np.round(L[1].weight.detach().numpy()[0] * 4096), -32767, 32767) if H else np.zeros(1)); o['B2'].append(np.round(L[1].bias.item() * 4096 * 4096) if H else 0)
    return {k: v if k == 'H' else np.array(v).astype(np.int64) for k, v in o.items()}
def judge(o, i, X):
    s = X @ o['W1'][i].T + o['B1'][i]; assert abs(s).max() < 2 ** 31
    if not o['H']: return s[:, 0]
    a = abs(s) >> 8; j = np.minimum(a, 1022) >> 3; t = np.where(a >= 1023, 4096, TAB[j] + ((a & 7) * (TAB[j + 1] - TAB[j]) >> 3)); v = (np.where(s < 0, -t, t) * o['W2'][i]).sum(1) + o['B2'][i]; assert abs(v).max() < 2 ** 31; return v
def scores(o, d): return [judge(o, i, x) for i, x in enumerate(feats(d))]
def run(s, d, t):
    """-> correct, joint attempts, decoder starts, iterations, judgements"""
    ok, it = d['ok'], d['it']; a = s[0] >= t[0]; g = (it[:, 0] <= CK) | (s[1] >= t[1]); good = a & g & ok[:, 0]; n = a * np.where(g, it[:, 0], CK); jd = 2 + (a & (it[:, 0] > CK)) - good; st = a.astype(int); j = ~good & (s[2] >= t[2]); r = j & (s[3] >= t[3]); jd = jd + j; h = (it[:, 1] <= CK) | (s[4] >= t[4]); w = r & h & ok[:, 1]; n = n + r * np.where(h, it[:, 1], CK); st = st + r; jd = jd + (r & (it[:, 1] > CK)); return good | w, j.astype(int), st, n, jd
def cycles(r, C, sel): g, j, st, n, jd = r; return C[0] + C[1] + st * C[2] + n * C[3] + j * (C[4] + C[1]) + sel * (jd * C[5] + C[6] * (1 + j))    # C[5]: one judgement, C[6]: features
def curve(s, d, C, MU):
    q = np.r_[.001, .003, .006, .01, .015, .02, .03, .04, .05, .065, .08, .1, .12, .14, .16, .18, .2, .225, .25, .275, .3, .33, .36, .4, .45, .5, .6]; G = [np.r_[LO, np.quantile(v, q).astype(np.int64)] for v in s]; T = {}; t = [LO] * 5
    for mu in (*MU[::-1], *MU):
        f = lambda u: (lambda r: cycles(r, C, 1).mean() + mu * (1 - r[0].mean()))(run(s, d, u)); c = [t] + ([T[mu]] if mu in T else []); v = [f(u) for u in c]; b, t = min(v), c[int(np.argmin(v))]
        while True:
            b0 = b
            for i in range(5):
                for g in G[i]:
                    u = t[:i] + [int(g)] + t[i + 1:]; w = f(u)
                    if w < b - 1e-6: b, t = w, u
            if b > b0 * .9999: break
        T[mu] = t
    return [T[m] for m in MU]

