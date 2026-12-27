"""Cheap receiver: first look and Viterbi for all frames; doubtful frames get second looks from stored weights and a fusion of the looks."""
from cheap import *; import torch
LK = [(3, 1), (12, 2), (64, 2)]; NL = 1 + len(LK)
def softw(q, p, w):
    """soft(q, p)[w] without computing the rest"""
    k = q[w.start - 255:w.stop]; e = np.convolve((np.sign(k) - k) ** 2, np.ones(256) / 256, 'valid') + 1e-3; return np.where(p[w] != 0, p[w], np.tanh(q[w] / e))
def hard(a, thr):
    """returns doubt, wrong (first look) for all frames, and for frames with doubt >= thr: index, features (404 x 4 looks x 4), info"""
    info, t, p, y, D = sim(*a); mu = MU[a[0]]; q, s = first(y, p, D, mu); z = mn(q, p); b = decode(z); d = doubt(z, b); e = (b != info).any(1); fl = np.flatnonzero(d >= thr); X = []
    u0 = soft(q, p) if len(fl) else None
    for f in fl:
        o = []; i = slice(P + 404 * f, P + 404 * f + 404); w = slice(i.start - 404, i.stop)
        for k in range(NL):
            v, u = q, u0
            if k:
                for _ in range(LK[k - 1][1]): v = relook(y, p, u, D, mu, LK[k - 1][0], f, s[f], q); u = u0.copy(); u[w] = softw(v, p, w)
            v = v.copy(); v[P - 1] = p[P - 1]; r = v[w.start - 256:i.stop + 20]; r = (np.sign(r) - r) ** 2; e16 = np.convolve(r[256:], np.ones(17) / 17, 'same')[404:808]; e256 = np.convolve(r[:-20], np.ones(256) / 256)[660:1064]
            o += [v[i], v[i.start - 1:i.stop - 1], np.log(e16 + 1e-3), np.log(e256 + 1e-3)]
        X.append(np.stack(o, 1))
    return d, e, fl, np.array(X, 'f').reshape(len(fl), 404, 4 * NL), info[fl].astype('i1'), b[fl].astype('i1'), (t[SL] * t[P - 1:SL.stop - 1]).reshape(F, 404)[fl].astype('i1')
mnt = lambda a, b: torch.sign(a * b) * torch.minimum(a.abs(), b.abs())
class Fuse(torch.nn.Module):
    """score = sum over looks of weight x min score; weights fixed (h=0) or set per bit by h tanh units from error levels and score sizes. use: looks that may be used"""
    def __init__(s, h, use): super().__init__(); s.use = use; n = len(use); s.w = torch.nn.Parameter(torch.full((2 * n,), .2)); s.h = h; s.n = torch.nn.Sequential(torch.nn.Linear(4 * n, h), torch.nn.Tanh(), torch.nn.Linear(h, 2 * n)) if h else None
    def forward(s, X):
        X = X.reshape(*X.shape[:-1], NL, 4)[..., s.use, :]; z = mnt(X[..., 0], X[..., 1]); zz = torch.cat([z, z * torch.exp(-X[..., 3]).clamp(max=60) / 10], -1)
        if not s.h: return (s.w * zz).sum(-1)
        i = torch.cat([X[..., 2] / 2 + 1, X[..., 3] / 2 + 1, z.abs(), z * torch.sign(z.sum(-1, keepdim=True))], -1); return ((s.w + s.n(i)) * zz).sum(-1)
def fit(net, X, Y, steps, bs=8192, lr=1e-2, seed=0):
    torch.manual_seed(seed); o = torch.optim.Adam(net.parameters(), lr); sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, steps)
    for _ in range(steps): i = torch.randint(len(Y), (bs,)); loss = torch.nn.functional.softplus(-Y[i] * net(X[i])).mean(); o.zero_grad(); loss.backward(); o.step(); sch.step()
    return net.eval()
def vit(z): z = np.ascontiguousarray(np.asarray(z, float).reshape(-1, 404)[:, c.inv]); n = len(z); o = np.concatenate([c.decode_data(np.ascontiguousarray(np.r_[z[i:i + F], np.ones((max(0, F - n + i), 404))]), 'soft')[:n - i] for i in range(0, n, F)]); return o
