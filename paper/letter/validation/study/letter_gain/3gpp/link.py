"""NB-IoT downlink block over channel models of the standard or the measured robot route; code, CRC and rate matching from nb.py. 12 subcarriers of 15 kHz, 14 symbols, NRS of one port (8 elements), 160 data elements.
Channels: EPA, ETU (3GPP TS 36.101/36.104 annex B; static within the block, as at 1 and 5 Hz); robot: DICHASUS CA02, half 0 (points 0 to 99) or 1 (100 to 199), a random 180 kHz slice of the measured 50 MHz, interpolated to 15 kHz,
common scaling, so that fading along the route and over frequency stays as measured; the two cells use different points and slices. Receivers model each channel as a constant, a slope and a curvature over frequency, the last two with a ridge."""
import sys; from nb import *; from pathlib import Path
PDP = dict(EPA=([0, 30, 70, 90, 110, 190, 410], [0, -1, -2, -3, -8, -17.2, -20.8]), ETU=([0, 50, 120, 200, 230, 500, 1600, 2300, 5000], [-1, -1, -1, 0, 0, 0, -3, -5, -7]), EVA=([0, 30, 150, 310, 370, 710, 1090, 1730, 2510], [0, -1.5, -1.4, -3.6, -.6, -9.1, -7, -12, -16.9]))
_n = [(5, 0), (5, 6), (6, 3), (6, 9), (12, 0), (12, 6), (13, 3), (13, 9)]; _d = [(l, k) for l in range(14) for k in range(12) if (l, k) not in _n]; _p = np.random.default_rng(0).permutation(160)
SC = torch.tensor([k for _, k in _n] + [_d[i][1] for i in _p]); KA = (SC - 5.5) / 5.5; BA = torch.stack([torch.ones(NR), KA, 1.5 * KA ** 2 - .6], 1).to(torch.complex64); D_ = 3; LAM = torch.tensor([.1, 5., 20.])      # data elements in a fixed random order: any part of them covers the band
def robot():
    H = np.load(Path(__file__).parent.parent.parent / 'transfer200/ca02_subset.npz')['csi']; H = H / np.sqrt((abs(H[:, 60:964]) ** 2).mean()); return torch.tensor(H, dtype=torch.complex64)
ROBOT = None
def channel(kind, n, g):
    """-> two (n, 12) responses over the subcarriers, mean power 1 each"""
    global ROBOT
    if kind.startswith('robot'):
        if ROBOT is None: ROBOT = robot()
        a = torch.randint(0, 100, (n,), generator=g); b = (a + torch.randint(1, 100, (n,), generator=g)) % 100; r = []
        for q in (a, b): f = 60 + 900 * torch.rand(n, 1, generator=g) + torch.arange(12) * 15e3 / (50e6 / 1024); i = f.long(); w = f - i; q = q[:, None] + 100 * int(kind[-1]); r.append((ROBOT[q, i] * (1 - w) + ROBOT[q, i + 1] * w) * torch.polar(torch.ones(n, 1), 2 * math.pi * torch.rand(n, 1, generator=g)))
        return r
    d, p = torch.tensor(PDP[kind][0]) * 1e-9, 10 ** (torch.tensor(PDP[kind][1]) / 10); p = p / p.sum(); E = torch.exp(-2j * math.pi * d[:, None] * torch.arange(12) * 15e3).to(torch.complex64); return [(cn(g, n, len(p)) * p.sqrt()) @ E for _ in range(2)]
def blocks3(kind, n, snr, sir, g):
    t = lambda v: torch.as_tensor(v, dtype=torch.float32).reshape(-1, 1); c, d = encode(torch.randint(0, 2, (n, A), generator=g)); e = d.reshape(n, -1)[:, RM].reshape(n, 160, 2); x = torch.cat([torch.randint(0, 4, (n, NP), generator=g), 2 * e[..., 0] + e[..., 1]], 1); b = torch.randint(0, 4, (n, NR), generator=g)
    h, q = channel(kind, n, g); H, G = h[:, SC], q[:, SC] * 10 ** (-t(sir) / 20); return c, x, H * Q[x] + G * Q[b] + 10 ** (-t(snr) / 20) * cn(g, n, NR), b, H, G
def pilots(y, x, n0, lam=torch.tensor([0., 1., 8.])):
    B = BA[:NP]; r = y[:, :NP] * Q[x[:, :NP]].conj(); return torch.linalg.solve(B.mH @ B + torch.diag(lam), (B.mH @ r.T)).T                       # (n, D_)
def simple3(y, x, n0): h = pilots(y, x, n0); H = h @ BA.T; v = ((y[:, :NP] - H[:, :NP] * Q[x[:, :NP]]).abs() ** 2).sum(1, keepdim=True) / (NP - 1); v = torch.maximum(v, n0[:, None]); return llr(y[:, NP:] * H[:, NP:].conj() / v), H, v
X16, Z16, K16 = Q.repeat_interleave(4), Q.repeat(4), torch.arange(4).repeat_interleave(4)
def dist3(y, x, H, G): d = (y[..., None] - H[..., None] * X16 - G[..., None] * Z16).abs() ** 2; d[:, :NP] = torch.where(K16 == x[:, :NP, None], d[:, :NP], torch.tensor(1e6)); return d
def em(y, x, th, v, n0, e):
    """one EM step on the first e elements; th (n, 2 D_): both cells"""
    n = len(y); B = BA[:e]; d = dist3(y[:, :e], x, th[:, :D_] @ B.T, th[:, D_:] @ B.T) / v[..., None]; w = torch.exp(-(d - d.min(2, keepdim=True)[0])); w = (w / w.sum(2, keepdim=True)).to(torch.complex64); ex, eb, c = w @ X16, w @ Z16, w @ (X16.conj() * Z16)
    A0 = (B.mH @ B)[None].expand(n, D_, D_); C = torch.einsum('ki,nk,kj->nij', B.conj(), c, B); M = torch.cat([torch.cat([A0, C], 2), torch.cat([C.mH, A0], 2)], 1) + torch.diag_embed(n0[:, None] * torch.cat([LAM, LAM])) + 1e-4 * torch.eye(2 * D_); r = torch.cat([torch.einsum('ki,nk->ni', B.conj(), ex.conj() * y[:, :e]), torch.einsum('ki,nk->ni', B.conj(), eb.conj() * y[:, :e])], 1); return torch.linalg.solve(M, r[..., None])[..., 0]
def joint3(y, x, n0, g, P=4, K1=4, e1=32, K2=2):
    """P random starts, K1 steps on e1 elements, the best continues for K2 steps on all -> reliabilities, H, G, fit residual over the noise floor"""
    n = len(y); h0 = pilots(y, x, n0); pw = (y.abs() ** 2).mean(1, keepdim=True); N0 = n0[:, None]; best = None
    for p in range(P):
        s0 = (pw - h0[:, :1].abs() ** 2 - N0).clamp_min(.02 * pw).sqrt(); a = h0[:, :1] + (p >= 2) * s0 * cn(g, n, 1) * .42; b = (pw - a.abs() ** 2 - N0).clamp_min(.02 * pw).sqrt() * torch.polar(torch.ones(n, 1), a.angle() + math.pi / 2 * ((p % 2) * .5 + .12 + .25 * (p // 2 % 2))); th = torch.cat([a, .5 * h0[:, 1:], b, 0 * h0[:, 1:]], 1); v = 4 * N0 + .1 * pw
        for i in range(K1): th = em(y, x, th, v, n0, e1); v = (v / 3).clamp_min(N0)
        s = dist3(y[:, :e1], x, th[:, :D_] @ BA[:e1].T, th[:, D_:] @ BA[:e1].T).min(2)[0].sum(1); best = (s, th) if best is None else (torch.minimum(s, best[0]), torch.where((s < best[0])[:, None], th, best[1]))
    th = best[1]
    for i in range(K2): th = em(y, x, th, N0, n0, NR)
    H, G = th[:, :D_] @ BA.T, th[:, D_:] @ BA.T; return (*soft(y, x, H, G, n0), H, G)
def soft(y, x, H, G, n0): d = dist3(y, x, H, G); r = d.min(2)[0].mean(1); D = d[:, NP:].reshape(len(y), 160, 4, 4).min(3)[0] / n0[:, None, None]; return torch.stack([torch.minimum(D[..., 2], D[..., 3]) - torch.minimum(D[..., 0], D[..., 1]), torch.minimum(D[..., 1], D[..., 3]) - torch.minimum(D[..., 0], D[..., 2])], -1).reshape(len(y), -1), r / n0
if __name__ == '__main__':
    torch.set_num_threads(1); snr, t0 = 20., time.time(); kind = sys.argv[1]
    for sir in (0, 5, 10):
        g = torch.Generator().manual_seed(791000000 + sir); c, x, y, b, H, G = blocks3(kind, 1000, snr, sir, g); n0 = torch.full((1000,), 10 ** (-snr / 10)); r = lambda L: round(good(L, c)[0].float().mean().item(), 3)
        print(kind, sir, 'simple', r(simple3(y, x, n0)[0]), 'joint', r(joint3(y, x, n0, g)[0]), 'joint, longer', r(joint3(y, x, n0, g, P=8, K1=6, e1=48, K2=4)[0]), 'told both', r(soft(y, x, H, G, n0)[0]), round(time.time() - t0), flush=True)

