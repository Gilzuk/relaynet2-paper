"""python test.py nb|rc FOLDER TAG CHANNEL... : all receivers on the packets FOLDER/TAG*_w_CHANNEL.npz -> rows. 95% intervals: bootstrap over packets and trainings.
Rivals are compared at the network's share of correct packets: their cycles are read from the lower convex hull over all prices (every point of it can be reached by mixing two settings), which favours the rivals."""
import sys, glob; from decide import *; import pandas as pd
def hull(x, y):
    o = np.argsort(x); h = []
    for p in zip(x[o], y[o]):
        while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) <= (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]): h.pop()
        h.append(p)
    h = np.array(h); return h[int(h[:, 1].argmin()):].T
def everyone(w, d, F, closed=True, price=None):
    """-> dict of arrays (packets, settings, 2: correct, cycles); network: (packets, 3 trainings, 2)"""
    pk = lambda H, q: pickle.load(open(f'{F}/sel_{w}_{H}_{q}.pkl', 'rb')); X = {}; z = lambda r: np.stack(r, 1).astype(np.float64); s0 = [np.zeros_like(v) for v in best_path(w, d)]
    X['full'] = z(out(w, d, s0, [LO] * NQ[w], 0, 0, closed))[:, None]; X['perfect'] = z(perfect(w, d))[:, None]
    X['simple'] = z(simple(w, d))[:, None]
    n = [pk(16, q) for q in range(3)]; X['network'] = np.stack([z(out(w, d, mod[w].scores(o, d), o['T'][o['main'] if price is None else o['MU'].index(price)], 1, 16, closed)) for o in n], 1); o = pk(0, 0); s = mod[w].scores(o, d); X['linear'] = np.stack([z(out(w, d, s, t, 1, 0, closed)) for t in o['T']], 1)
    r = pk(-1, 0); s = one(w, d, r['pick']); X['one'] = np.stack([z(out(w, d, s, t, 0, 0, closed)) for t in r['one']], 1); s = best_path(w, d); X['decoder'] = np.stack([z(out(w, d, s, t, 0, 0, closed)) for t in r['dec']], 1); return X
def summary(w, X, B=1000, seed=42):
    g = np.random.default_rng(seed); n = len(X['full']); K = list(X); W = g.multinomial(n, np.full(n, 1 / n), B).astype(np.float32) / n if B else None; Wt = g.multinomial(3, np.full(3, 1 / 3), B) / 3 if B else None
    def stats(m):
        """m: means per receiver (settings, 2); network already averaged over trainings"""
        f, p, q = m['full'][0], m['perfect'][0], m['network'][0]; r = dict(saved=1 - q[1] / f[1], lost=f[0] - q[0], of_perfect=(f[1] - q[1]) / (f[1] - p[1]), saved_perfect=1 - p[1] / f[1])
        for k in ('linear', 'one', 'decoder'): h = hull(*m[k].T); e = np.interp(q[0], *h); r['saved_' + k] = 1 - e / f[1]; r['against_' + k] = 1 - q[1] / e
        return r
    m = {k: v.mean(0) for k, v in X.items()}; m['network'] = m['network'].mean(0, keepdims=True); r = stats(m); d = dict(n=n, simple=m['simple'][0, 0], full=m['full'][0, 0], network=m['network'][0, 0], M_simple=m['simple'][0, 1] / 1e6, M_full=m['full'][0, 1] / 1e6, M_network=m['network'][0, 1] / 1e6, M_perfect=m['perfect'][0, 1] / 1e6) | r
    if B:
        b = {k: (W @ v.reshape(n, -1).astype(np.float32)).reshape(B, *v.shape[1:]).astype(np.float64) for k, v in X.items()}; b['network'] = np.einsum('bt,bti->bi', Wt, b['network'])[:, None]; Z = [stats({k: v[i] for k, v in b.items()}) for i in range(B)]
        for k in r: d[k + '_lo'], d[k + '_hi'] = np.quantile([z[k] for z in Z], [.025, .975])
    return d
if __name__ == '__main__':
    A = sys.argv[1:]; w, F, tag = A[:3]; R = []; from itertools import product
    for ch in A[3:]:
        d = data(w, load(sorted(glob.glob(f'{F}/{tag}*_{w}_{ch}.npz')))[0])
        for p in (PRICE[w], *[v for v in MU[w] if v > PRICE[w]][:1]): R.append(dict(receiver=w, channel=ch, price=p) | summary(w, everyone(w, d, F, True, p), 200)); q = R[-1]; print(ch, p / 1e6, {k: round(float(q[k]), 4) for k in q if not k.endswith(('_lo', '_hi')) and k not in ('receiver', 'channel', 'price')}, 'lost_hi', round(q['lost_hi'], 4), 'against linear', round(q['against_linear_lo'], 3), round(q['against_linear_hi'], 3), 'one', round(q['against_one_lo'], 3), round(q['against_one_hi'], 3), flush=True)
