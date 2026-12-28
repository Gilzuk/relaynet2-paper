"""More than one interfering cell: K cells, each with its own channel and data. python crowd.py explore CHANNEL N SEED F
mode total: the K cells share the interference power drawn for the block (SIR -3 to 15 dB); mode each: every cell has that power, so the interference grows with K."""
import sys, pickle; ARG = sys.argv[1:]; sys.argv = ['x']; from rx import *; import rx_sel as R, pandas as pd, itertools
def crowd(kind, n, seed, K, mode, rel=None, snr=None, sir=None):
    """rel: powers of the cells in dB relative to the strongest (default: all equal) -> input of rx.go, and the true links for the bounds"""
    g = torch.Generator().manual_seed(seed); f = lambda v, lo, w: lo + w * torch.rand(n, generator=g) if v is None else torch.full((n,), float(v)); snr, sir = f(snr, 5, 20), f(sir, -3, 18); t = lambda v: v.reshape(-1, 1)
    c, d = encode(torch.randint(0, 2, (n, A), generator=g)); e = d.reshape(n, -1)[:, RM].reshape(n, 160, 2); x = torch.cat([torch.randint(0, 4, (n, NP), generator=g), 2 * e[..., 0] + e[..., 1]], 1); H = channel(kind, n, g)[0][:, SC]
    p = 10 ** (torch.tensor(rel or [0.] * K) / 10); p = p / p.sum() if mode == 'total' else p; G = [channel(kind, n, g)[1][:, SC] * 10 ** (-t(sir) / 20) * p[k].sqrt() for k in range(K)]; b = [torch.randint(0, 4, (n, NR), generator=g) for _ in range(K)]
    n0 = 10 ** (-snr / 10); y = H * Q[x] + sum(a * Q[v] for a, v in zip(G, b)) + t(n0.sqrt()) * cn(g, n, NR); Y, N = quant(y, n0)
    return dict(Y=Y, K=x[:, :NP].numpy().astype(np.uint8).copy(), N=N, R=np.round(np.random.default_rng(seed).normal(size=(n, 4, 4, 2)) / 2 ** .5 * 4096).astype(np.int16), C=c.numpy().astype(np.uint8).copy()), (y, c, H, G, n0)
def told(T, k):
    """blocks decoded by a receiver told the channels of the wanted cell and of the k strongest others (mean power); the rest counts as noise"""
    y, c, H, G, n0 = T; o = torch.stack([(a.abs() ** 2).mean(1) for a in G]).argsort(0, descending=True); GG = torch.stack(G); r = []
    for s in range(0, len(y), 500):
        z = slice(s, s + 500); m = len(y[z]); G_ = [GG[o[j, z], torch.arange(s, s + m)] for j in range(len(G))]; v = n0[z, None] + sum(((a.abs() ** 2) for a in G_[k:]), torch.zeros(m, NR)); D = torch.stack([y[z] - H[z] * q for q in Q], -1)[..., None]
        for a in G_[:k]: D = (D[..., None] - (a[..., None] * Q)[:, :, None, None]).flatten(3)
        d = torch.logsumexp(-(D.abs() ** 2) / v[..., None, None], 3)[:, NP:]; bits = [[max_(d, 0, 1), max_(d, 2, 3)], [max_(d, 0, 2), max_(d, 1, 3)]]; L = torch.stack([bits[0][0] - bits[0][1], bits[1][0] - bits[1][1]], -1).reshape(m, -1); r.append(good(L * SGN, c[z])[0])
    return torch.cat(r).numpy()
max_ = lambda d, i, j: torch.logaddexp(d[..., i], d[..., j]); SGN = 1.
def signcheck():
    """sign of the reliabilities expected by good(): the one that decodes clean blocks"""
    global SGN; _, T = crowd('EPA', 50, 1, 1, 'total', snr=30, sir=20); r = []
    for SGN in (1., -1.): r.append(told(T, 1).mean())
    SGN = 1. if r[0] > r[1] else -1.; assert max(r) > .9, r
if __name__ == '__main__' and ARG[0] == 'explore':
    kind, n, seed, F = ARG[1], int(ARG[2]), int(ARG[3]), ARG[4]; torch.set_num_threads(1); signcheck(); o = pickle.load(open(f'{F}/sel_16_0.pkl', 'rb')); C = pd.read_csv(HD / 'rx_parts-O3_network.csv').cycles.to_numpy()
    for mode, K, rel in [('total', k, None) for k in (1, 2, 3, 4, 8)] + [('total', 2, [0, -6]), ('total', 2, [0, -10])] + [('each', k, None) for k in (2, 3, 4)]:
        s, T = crowd(kind, n, seed + 10 * K, K, mode, rel); d = split(go(s, lib())); b = R.run(R.scores(o, d), d['ok'], [-2 ** 31] * 6); r = R.run(R.scores(o, d), d['ok'], o['T'][3]); w = [R.cycles(b, C, 0).mean(), R.cycles(r, C, 1).mean()]
        print(kind, mode, K, rel or '', f"simple {d['ok'][:, 0].mean():.3f} full {b[0].mean():.3f} network {r[0].mean():.3f} work {w[1] / w[0]:.3f} Mcyc {w[0] / 1e6:.2f} | told the strongest {told(T, 1).mean():.3f}" + ''.join(f' {k}: {told(T, k).mean():.3f}' for k in range(2, min(K, 3) + 1)), flush=True)
