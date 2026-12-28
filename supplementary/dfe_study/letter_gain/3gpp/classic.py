"""Classical receivers for gsm.py. All work on the derotated samples; errors are counted on the 114 data symbols of a burst."""
import sys, time, numpy as np, torch
from gsm import *
def trellis(y, H, G, first=3, last=147):
    """joint Viterbi over own taps H (n, Lh) and interferer taps G (n, Lg or 0): decisions of s and b. State: the last Lh-1 own and Lg-1 interferer symbols"""
    n, Lh, Lg = len(y), H.shape[1], G.shape[1]; a = Lh - 1; b = max(Lg - 1, 0); S = 2 ** (a + b); nb = 2 if Lg else 1; pm = lambda v, L: torch.tensor([[1. - 2 * ((x >> k) & 1) for k in range(L)] for x in v]).reshape(len(v), L)
    st = np.arange(S); ow, ot = st & (2 ** a - 1), st >> a; prev, val = [], []                    # new state from (old state, new own bit, new interferer bit)
    frm = [[] for _ in range(S)]
    for q in st:
        for u in (0, 1):
            for v in range(nb): fo, fi = (ow[q] << 1 | u), (ot[q] << 1 | v) if Lg else 0; frm[(fo & (2 ** a - 1)) | ((fi & (2 ** b - 1)) << a if Lg else 0)].append((q, fo, fi))
    P = torch.tensor([[x[0] for x in f] for f in frm]); vo = (pm(range(2 ** Lh), Lh).to(H.dtype) @ H.T).T; vi = (pm(range(2 ** Lg), Lg).to(H.dtype) @ G.T).T if Lg else torch.zeros(n, 1, dtype=H.dtype)
    io, ii = torch.tensor([[x[1] for x in f] for f in frm]), torch.tensor([[x[2] for x in f] for f in frm]); V = vo[:, io] + vi[:, ii]; M = torch.zeros(n, S); back = []
    for t in range(first, last + 1):
        c = M[:, P] + (y[:, t, None, None] - V).abs() ** 2; M, k = c.min(2); back.append(k)
    q = M.argmin(1); s = torch.ones(n, N + 8); bb = torch.ones(n, N + 8); r = torch.arange(n)
    for t in range(last, first - 1, -1):
        s[:, t] = 1. - 2 * (q & 1); bb[:, t] = 1. - 2 * ((q >> a) & 1) if b else 1.; q = P[q, back[t - first][r, q]]
    return s[:, :N], bb[:, :N]
def ls(y, X, reg=0.): X = X.to(torch.complex64); A = X.mH @ X + reg * torch.eye(X.shape[-1]); h = torch.linalg.solve(A, X.mH @ y[..., None]); return h[..., 0], ((y[..., None] - X @ h).abs() ** 2).sum((-1, -2))
def tscs(c, a, b, L): full = torch.zeros(8, N); full[:, MID] = TSC; return cols(full[c], a, b, L)
def joint(y, own, Lh, Lg, reg=.3, passes=0):
    a = 61 + max(Lh, Lg) - 1; b = 87; Y = y[:, a:b]; best = None
    for c in range(8):
        X = torch.cat([tscs(own, a, b, Lh), tscs(torch.full_like(own, c), a, b, Lg)], 2); h, e = ls(Y, X, reg); e = torch.where(own == c, 1e9, e.float()); best = (e, h) if best is None else (torch.minimum(e, best[0]), torch.where((e < best[0])[:, None], h, best[1]))
    h = best[1]; s, bb = trellis(y, h[:, :Lh], h[:, Lh:])
    for _ in range(passes): h, _ = ls(y[:, 8:145], torch.cat([cols(s, 8, 145, Lh), cols(bb, 8, 145, Lg)], 2), reg); s, bb = trellis(y, h[:, :Lh], h[:, Lh:])
    return s
def alone(y, own, L=4, passes=0):
    h, _ = ls(y[:, 60 + L:87], tscs(own, 60 + L, 87, L), .1); s, _ = trellis(y, h, h[:, :0]); return s
def linear(y, s0, own, M=5, reg=1., passes=2):
    """linear single-antenna interference cancellation: real weights on the real and imaginary parts of M samples, trained on the training sequence, then on its own decisions"""
    Z = torch.stack([y[:, m:N - 0 + m - 4 + 4][:, :N] for m in range(M)], -1) if False else torch.stack([torch.nn.functional.pad(y, (0, 4))[:, m:N + m] for m in range(M)], -1); Z = torch.cat([Z.real, Z.imag], -1); T = TSC[own]; X = Z[:, MID]; I = torch.eye(2 * M)
    w = torch.linalg.solve(X.mT @ X + reg * I, X.mT @ T[..., None]); o = (Z @ w)[..., 0]
    for _ in range(passes): d = torch.sign(o); d[:, MID] = T; w = torch.linalg.solve(Z.mT @ Z + reg * I, Z.mT @ d[..., None]); o = (Z @ w)[..., 0]
    return o
def truth(y, s, b, Lh, Lg): h, _ = ls(y[:, 8:145], torch.cat([cols(s, 8, 145, Lh), cols(b, 8, 145, Lg)], 2)); return trellis(y, h[:, :Lh], h[:, Lh:])[0]
ber = lambda o, s: ((o[:, DATA] > 0) != (s[:, DATA] > 0)).float().mean().item()
if __name__ == '__main__':
    torch.set_num_threads(2); sir = float(sys.argv[1]); snr = float(sys.argv[2]); g = torch.Generator().manual_seed(740000000); s, own, b, oth, y = bursts(1000, snr, sir, g); t0 = time.time()
    for n, f in (('ignore interferer, 8 states', lambda: alone(y, own)), ('linear canceller', lambda: linear(y, s, own)), ('joint 3+3, 16 states', lambda: joint(y, own, 3, 3)), ('joint 4+4, 64 states', lambda: joint(y, own, 4, 4)), ('joint 3+3, 2 more passes', lambda: joint(y, own, 3, 3, passes=2)), ('joint 4+4, 2 more passes', lambda: joint(y, own, 4, 4, passes=2)), ('joint 4+5, 2 more passes', lambda: joint(y, own, 4, 5, passes=2)), ('joint 4+5, told the channel', lambda: truth(y, s, b, 4, 5))): print(sir, snr, n.ljust(30), '%.4f' % ber(f(), s), round(time.time() - t0), flush=True)
