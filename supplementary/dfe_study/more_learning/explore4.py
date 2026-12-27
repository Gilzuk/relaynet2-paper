"""Exploration 4: one classifier that fuses four linear looks (first; later symbols 3, 12, 64). Same trained classifier for halls and Echo64. python explore4.py WORKDIR"""
from stage2 import *; import torch, time; T0 = time.time(); GS = (3, 12, 64)
conds = [(5, 14), (20, 14), (70, 14), ('echo', 11)]
def looks(a):
    w, b, snr = a; info, t, p, y, D = sim(w, b, snr); q = raw(y, p, D, dict(out='dfe', mu=MU[w]))[1]; o = []
    for k in [q] + [look(y, p, look(y, p, q, D, MU[w], G, 1), D, MU[w], G, 1) for G in GS]:
        k = k.copy(); k[P - 1] = p[P - 1]; e = (np.sign(k) - k) ** 2; e16 = np.convolve(e, np.ones(17) / 17, 'same'); e256 = np.convolve(e, np.ones(256) / 256)[:len(k)]
        o += [k[SL], k[P - 1:SL.stop - 1], np.log(e16[SL] + 1e-3), np.log(e256[SL] + 1e-3)]
    return np.stack(o, 1).astype('f'), (t[SL] * t[P - 1:SL.stop - 1]).astype('i1'), info.astype('i1')
mnt = lambda a, b: torch.sign(a * b) * torch.minimum(a.abs(), b.abs())
def Zs(X): return torch.stack([mnt(X[:, 4 * i], X[:, 4 * i + 1]) for i in range(4)], 1)
def prep(X): z = Zs(X); e = X[:, [2, 3, 6, 7, 10, 11, 14, 15]]; return torch.cat([z, z * torch.exp(-e[:, 1::2]).clamp(max=60) / 10, z * torch.exp(-e[:, 0::2]).clamp(max=60) / 10], 1), e
class Net(torch.nn.Module):
    """odd in the scores: weights of the looks chosen by a tiny network from the error levels and |scores|; h=0 gives fixed weights (the linear classifier)"""
    def __init__(s, h): super().__init__(); s.w = torch.nn.Parameter(torch.full((12,), .1)); s.h = h; s.n = torch.nn.Sequential(torch.nn.Linear(24, h), torch.nn.Tanh(), torch.nn.Linear(h, 12)) if h else None
    def forward(s, X): z, e = prep(X); g = s.w + (s.n(torch.cat([e / 2 + 1, z[:, :4].abs(), z.abs()[:, 4:8], z[:, :4] * torch.sign(z.sum(1))[:, None], z[:, 4:8] * torch.sign(z.sum(1))[:, None]], 1)) if s.h else 0); return (g * z).sum(1)
if __name__ == '__main__':
    torch.set_num_threads(2); torch.manual_seed(1)
    with Pool(2) as pool:
        tr = pool.map(looks, [(w, 50000 + b, s + (-2, 0, 2)[b % 3]) for w, s in conds for b in range(120)], chunksize=4); te = {w: pool.map(looks, [(w, 60000 + b, s) for b in range(300 if w != 'echo' else 120)], chunksize=4) for w, s in conds}
    X = torch.tensor(np.concatenate([a[0] for a in tr])); Y = torch.tensor(np.concatenate([a[1] for a in tr]).astype('f')); print(len(Y), 'bits', round(time.time() - T0), 's', flush=True)
    def fit(net, steps, lr=1e-2):
        o = torch.optim.Adam(net.parameters(), lr); sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, steps)
        for _ in range(steps): i = torch.randint(len(Y), (8192,)); loss = torch.nn.functional.softplus(-Y[i] * net(X[i])).mean(); o.zero_grad(); loss.backward(); o.step(); sch.step()
        return net
    nets = {'linear fusion': fit(Net(0), 1500), 'network 8': fit(Net(8), 4000), 'network 24': fit(Net(24), 4000)}; print('trained', round(time.time() - T0), 's', flush=True)
    F_ = {'paper (product)': lambda X: X[:, 0] * X[:, 1]} | {n: (lambda X, i=i: Zs(X)[:, i]) for i, n in enumerate(['look 1', 'look 2, 3 later', 'look 2, 12 later', 'look 2, 64 later'])} | {'smallest error': lambda X: Zs(X).gather(1, X[:, [3, 7, 11, 15]].argmin(1, keepdim=True))[:, 0]} | nets
    with Pool(2) as pool:
        for w, s in conds:
            R = {}
            for n, f in F_.items(): R[n] = np.array(pool.map(fe, [(f(torch.tensor(a[0])).detach().numpy(), a[2]) for a in te[w]], chunksize=8))[:, 0] * 100 / F
            for n, r in R.items(): d = r - R['linear fusion']; print(f'{w!s:5s}{n:18s} bad frames {r.mean():.3f}%   minus linear fusion {d.mean():+.3f} +- {1.96 * d.std() / len(d) ** .5:.3f}', flush=True)
    print(round(time.time() - T0), 's')
