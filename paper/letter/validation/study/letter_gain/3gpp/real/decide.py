"""Who decides, on stored outcomes of all steps (gen.py). Per packet: correct and cycles.
full: nothing skipped; network, linear: the selectors; perfect: knows all outcomes in advance and takes the cheapest way to a correct packet, or none; decoder rule: only stops the decoder after its first part when one number is below a threshold (NB-IoT: score of the best path over the sum of the reliabilities; its lead over the second best path was tried and saves nothing; RedCap: failed checks);
one number: for each question the single input that predicts best on the training packets, with a threshold. NB-IoT, wrap rule (wrap-around Viterbi, known): if the best path after round one starts and ends in the same state, the decoding ends there, for every receiver.
No cycles are charged for deciding to 'perfect', 'decoder rule' and 'one number'. All thresholds: least mean of cycles + price x lost packets on the threshold packets."""
import sys, pickle; from pathlib import Path; HM = Path(__file__).resolve().parent; T3 = HM.parent; _s = sys.argv; sys.argv = ['x']; sys.path[:0] = [str(HM), str(T3 / 'redcap'), str(T3 / 'chip'), str(T3)]; import numpy as np, rx, rc, rx_sel, rc_sel, selector; from costs import cost; sys.argv = _s
LO = -2 ** 31; PRICE = dict(nb=60e6, rc=400e6); MU = dict(nb=(20e6, 30e6, 45e6, 60e6, 80e6, 100e6, 150e6, 220e6, 320e6, 500e6, 1000e6), rc=(100e6, 200e6, 300e6, 400e6, 600e6, 1000e6, 2000e6, 5000e6)); TRAIN = dict(nb=('EPA', 'ETU', 'robot0'), rc=('TDL-A30', 'TDL-C300', 'robot0')); NQ = dict(nb=6, rc=5)
mod = dict(nb=rx_sel, rc=rc_sel)
def load(files):
    Z = [np.load(f) for f in files]; return tuple(np.concatenate([z[k] for z in Z]) for k in ('o', 'snr', 'sir'))
def data(w, o): return rx.split(o[:, :68]) | dict(closed=o[:, 68:73]) if w == 'nb' else rc.split(o)
def arg(w, d): return d['ok'] if w == 'nb' else d
def run_closed(s, ok, t, cl):
    """as rx_sel.run, but a decoding whose best path is already closed after round one ends there: no judgement, no further rounds"""
    p1, pany, pc, pm, q0, qd = s; n = len(ok); shut = cl > 0; ok = np.where(shut, cl == 3, ok); f = p1 >= t[0]; full = f & (shut[:, 0] | (q0 >= t[4])); good = full & ok[:, 0]; r1, r3, at, ju = f.astype(int), (full & ~shut[:, 0]).astype(int), np.zeros(n, int), 1 + (f & ~shut[:, 0]); ju = ju + ~good; live = ~good & (pany >= t[1])
    for i in range(4):
        at += live; ju += live; rd = live & (pc[:, i] >= t[2]); r1 += rd; c = shut[:, i + 1]; ju += rd & ~c; fl = rd & (c | (qd[:, i] >= t[5])); r3 += fl & ~c; w = fl & ok[:, i + 1]; good |= w; live = live & ~w
        if i < 3: ju += live; live = live & (pm[:, i] >= t[3])
    return good, r1, r3, at, ju
def perfect(w, d):
    C = cost(w, 0)
    if w == 'nb': cl = d['closed']; ok = np.where(cl > 0, cl == 3, d['ok']); any_ = ok.any(1); k = ok.argmax(1); return any_, C[0] + any_ * (C[3] + C[4] + (cl[np.arange(len(k)), k] == 0) * C[5] + k * (C[6] + C[7]))
    ok, it = d['ok'], d['it']; a, b = ok[:, 0], ~ok[:, 0] & ok[:, 1]; return ok.any(1), C[0] + C[1] + a * (C[2] + it[:, 0] * C[3]) + b * (C[4] + C[1] + C[2] + it[:, 1] * C[3])
def simple(w, d):
    C = cost(w, 0)
    if w == 'nb': cl = d['closed'][:, 0]; return np.where(cl > 0, cl == 3, d['ok'][:, 0]), C[0] + C[3] + C[4] + (cl == 0) * C[5]
    return d['ok'][:, 0], C[0] + C[1] + C[2] + d['it'][:, 0] * C[3]
def best_path(w, d):
    """scores of the decoder rule"""
    n = len(d['ok']); z = np.zeros(n, np.int64)
    return [z, z, np.zeros((n, 4), np.int64), np.zeros((n, 4), np.int64), d['fd0'][:, 0].astype(np.int64), d['fd'][:, :, 0].astype(np.int64)] if w == 'nb' else [z, -d['bad'][:, 0, 3].astype(np.int64), z, z, -d['bad'][:, 1, 3].astype(np.int64)]
def targets(w, d):
    ok = d['ok']
    if w == 'rc': return [(slice(None), ok[:, j]) for j in (0, 0, 1, 1, 1)]
    fail = ~ok[:, 1:]; later = np.stack([ok[:, i + 2:].any(1) if i < 3 else np.zeros(len(ok), bool) for i in range(4)], 1); use = fail.copy(); use[:, -1] = False; every = np.ones((len(ok), 4), bool); return [(slice(None), ok[:, 0]), (slice(None), ok[:, 1:].any(1)), (every, ok[:, 1:].ravel()), (use, later[use]), (slice(None), ok[:, 0]), (every, ok[:, 1:].ravel())]
def auc(x, y): u, i = np.unique(x, return_inverse=True); c = np.bincount(i); r = (np.cumsum(c) - (c - 1) / 2)[i]; p = y.sum(); return (r[y].sum() - p * (p + 1) / 2) / (p * (len(y) - p))
def inputs(w, d): return rx_sel.inputs(d) if w == 'nb' else rc_sel.feats(d)
def pick(w, d):
    """one number: (input, sign) for every question, best area under the curve on the training packets"""
    r = []
    for x, (u, y) in zip(inputs(w, d), targets(w, d)): a = [auc(x[u][..., j].ravel(), y) for j in range(x.shape[-1])]; j = int(np.argmax(np.abs(np.array(a) - .5))); r.append((j, 1 if a[j] > .5 else -1, round(a[j], 4)))
    return r
def one(w, d, p): return [q * x[..., j].astype(np.int64) for x, (j, q, _) in zip(inputs(w, d), p)]
def out(w, d, s, t, sel, H=0, closed=True):
    """-> correct, cycles; the test for a closed path is always charged"""
    if w == 'rc': r = rc_sel.run(s, d, t); return r[0], rc_sel.cycles(r, cost(w, H), sel)
    C = cost(w, H); r = run_closed(s, d['ok'], t, d['closed'] if closed else 0 * d['closed']); return r[0], rx_sel.cycles(r, C, sel) + (0 if sel or not closed else r[1] * C[4])
def tune(w, s, d, prices, sel=0, H=0):
    """thresholds for every price: coordinate search over quantiles, from the neighbouring price, down and up"""
    q = np.r_[.001, .002, .004, .007, .01, .015, .02, .03, .04, .05, .065, .08, .1, .12, .14, .16, .18, .2, .225, .25, .275, .3, .33, .36, .4, .45, .5, .6]; G = [np.r_[LO, np.quantile(v, q).astype(np.int64)] if np.ptp(v) else [LO] for v in s]; t = [LO] * NQ[w]; T = {}
    for mu in (*prices[::-1], *prices):
        f = lambda u: (lambda c, k: k.mean() + mu * (1 - c.mean()))(*out(w, d, s, u, sel, H)); c = [t] + ([T[mu]] if mu in T else []); v = [f(u) for u in c]; b, t = min(v), c[int(np.argmin(v))]
        while True:
            b0 = b
            for i in range(NQ[w]):
                for g in G[i]:
                    u = t[:i] + [int(g)] + t[i + 1:]; x = f(u)
                    if x < b - 1e-6: b, t = x, u
            if b > b0 * .9999: break
        T[mu] = t
    return [T[m] for m in prices]
def train_nb(d, H, seed):
    """as rx_sel.train; the two questions inside the decoder learn only from decodings that the wrap rule has not ended"""
    X, T = inputs('nb', d), targets('nb', d); op = d['closed'] == 0; ok = d['ok']; T[4] = (op[:, 0], ok[op[:, 0], 0]); T[5] = (op[:, 1:], ok[:, 1:][op[:, 1:]]); o = dict(H=H, W1=[], B1=[], W2=[], B2=[])
    for x, (u, y), ni in zip(X, T, rx_sel.NI):
        x = x[u].reshape(-1, 13)[:, :ni].astype(np.float32); m, s = x.mean(0), x.std(0) + 1e-6; f = selector.fit(x, y, H, seed, 10000 if H else 4000); L = [l for l in (f.net if H else [f.net]) if hasattr(l, 'weight')]; w = L[0].weight.detach().numpy() / s; b = L[0].bias.detach().numpy() - w @ m; q = np.clip(np.round(w * 65536), -32767, 32767); q = np.concatenate([q, np.zeros((len(q), 13 - ni))], 1); o['W1'].append(q); o['B1'].append(np.round(b * 65536 + ((w * 65536)[:, :ni] - q[:, :ni]) @ m))
        o['W2'].append(np.clip(np.round(L[1].weight.detach().numpy()[0] * 4096), -32767, 32767) if H else np.zeros(1)); o['B2'].append(np.round(L[1].bias.item() * 4096 * 4096) if H else 0)
    return {k: v if k == 'H' else np.array(v).astype(np.int64) for k, v in o.items()}

