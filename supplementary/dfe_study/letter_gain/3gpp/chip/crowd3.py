"""Prototype in floating point: joint attempt for K unknown cells (states 4^(K+1)), the EM search of link.py generalised. python crowd3.py CHANNEL N SEED MODE K_REAL K_MODEL STARTS [REL...]"""
import sys; a = sys.argv[1:]; sys.argv = ['x']; import crowd as W; from crowd import *
def states(K): return torch.stack([torch.arange(4 ** (K + 1)) // 4 ** (K - j) % 4 for j in range(K + 1)])       # (K+1, S), wanted cell first
def step(y, x, th, v, n0, e, X, I, reg=True):
    n, K, B = len(y), len(I), BA[:e]; Hs = torch.einsum('nkd,ed->nke', th, B); d = (y[:, :e, None] - torch.einsum('nke,ks->nes', Hs, X)).abs() ** 2; d[:, :NP] = torch.where(I[0] == x[:, :NP, None], d[:, :NP], torch.tensor(1e6)); m = d.min(2)[0]
    if not reg: return d, m
    w = torch.softmax(-d / v[..., None], 2).to(torch.complex64); M = torch.einsum('nes,is,js->neij', w, X.conj(), X) if K < 3 else (w @ (X.conj()[:, None] * X[None]).reshape(K * K, -1).T).reshape(n, e, K, K); ex = w @ X.conj().T
    A = torch.einsum('ep,neij,eq->nipjq', B.conj(), M, B).reshape(n, K * D_, K * D_); r = torch.einsum('ep,nei,ne->nip', B.conj(), ex, y[:, :e]).reshape(n, -1); A = A + torch.diag_embed(n0[:, None] * LAM.repeat(K)) + 1e-4 * torch.eye(K * D_); return torch.linalg.solve(A, r[..., None])[..., 0].reshape(n, K, D_)
def attempt(y, x, n0, g, K, P, K1=6, e1=64, K2=4):
    I = states(K); X = Q[I]; h0 = pilots(y, x, n0); pw = (y.abs() ** 2).mean(1, keepdim=True); N0 = n0[:, None]; best = None; s0 = (pw - h0[:, :1].abs() ** 2 - N0).clamp_min(.02 * pw).sqrt()
    for p in range(P):
        th = torch.zeros(len(y), K + 1, D_, dtype=torch.complex64); th[:, 0, :1] = h0[:, :1] + (p > 0) * .42 * s0 * cn(g, len(y), 1); u = cn(g, len(y), K); th[:, 1:, 0] = s0 * u / (u.abs() ** 2).sum(1, keepdim=True).sqrt()
        for k in range(K1): th = step(y, x, th, torch.maximum(N0, pw * .1 * .4 ** k), n0, e1, X, I)
        q = step(y, x, th, N0, n0, e1, X, I, False)[1].mean(1)
        if best is None: best, bq = th, q
        else: z = q < bq; best = torch.where(z[:, None, None], th, best); bq = torch.where(z, q, bq)
    for k in range(K2): best = step(y, x, best, N0, n0, NR, X, I)
    d, m = step(y, x, best, N0, n0, NR, X, I, False); v = torch.maximum(n0, m.mean(1)); l = torch.stack([torch.logsumexp(-d[:, NP:, I[0] == j] / v[:, None, None], 2) for j in range(4)], -1); return torch.stack([max_(l, 0, 1) - max_(l, 2, 3), max_(l, 0, 2) - max_(l, 1, 3)], -1).reshape(len(y), -1) * W.SGN
if __name__ == '__main__':
    torch.set_num_threads(1); signcheck(); kind, n, seed, mode, K, KM, P = a[0], int(a[1]), int(a[2]), a[3], int(a[4]), int(a[5]), int(a[6]); rel = [float(v) for v in a[7:]] or None; ok = []; si = []; tk = []; g = torch.Generator().manual_seed(seed + 5)
    t0 = time.time()
    for i in range(0, n, 250):
        s, T = crowd(kind, 250, seed + i, K, mode, rel); y, c, H, G, n0 = T; x = torch.cat([torch.tensor(s['K'].astype(np.int64)), torch.zeros(250, 160, dtype=torch.int64)], 1); u = good(simple3(y, x, n0)[0], c)[0]; o = [good(attempt(y, x, n0, g, KM, P), c)[0] for _ in range(2)]; si.append(u); ok.append(torch.stack([u | o[0], u | o[0] | o[1]])); tk.append(torch.tensor(told(T, min(K, 3))))
    print(*a, f'simple {torch.cat(si).float().mean():.3f} | with 1, 2 attempts', (torch.cat(ok, 1).float().mean(1)).numpy().round(3), f'told {torch.cat(tk).float().mean():.3f}', round(time.time() - t0), 's', flush=True)
