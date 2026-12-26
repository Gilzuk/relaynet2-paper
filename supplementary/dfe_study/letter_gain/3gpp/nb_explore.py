"""Exploration for nb.py: python nb_explore.py em SNR | net HIDDEN STEPS SEED"""
import sys; from nb import *
def joint2(y, x, n0, P, K1, e1, S2, K2, g):
    """P starts (pilot estimate disturbed at random, any phase, both powers), K1 EM steps on e1 elements, the S2 best continue for K2 steps on all elements -> (H, G); also swaps nothing: the known elements tell the cells apart"""
    n = len(y); X, Z = Q.repeat_interleave(4), Q.repeat(4); K = torch.arange(4).repeat_interleave(4); h0 = simple(y, x)[1]; pw = (y.abs() ** 2).mean(1, keepdim=True)
    def step(Y, H, G, v):
        d = (Y[..., None] - (H * X + G * Z)[:, None]).abs() ** 2 / v[..., None]; d[:, :NP] = torch.where(K == x[:, :NP, None], d[:, :NP], torch.tensor(1e6)); m = d.min(2, keepdim=True)[0]; w = torch.exp(-(d - m)); w = (w / w.sum(2, keepdim=True)).to(X.dtype); e = Y.shape[1]
        ex, eb, c = w @ X, w @ Z, (w @ (X.conj() * Z)).sum(1, keepdim=True); a1, a2 = (Y * ex.conj()).sum(1, keepdim=True), (Y * eb.conj()).sum(1, keepdim=True); q = e * e - c.abs() ** 2 + 1.; return (e * a1 - c * a2) / q, (e * a2 - c.conj() * a1) / q
    def score(Y, H, G): d = (Y[..., None] - (H * X + G * Z)[:, None]).abs() ** 2; d[:, :NP] = torch.where(K == x[:, :NP, None], d[:, :NP], torch.tensor(1e6)); return d.min(2)[0].sum(1)
    C = []
    for p in range(P):
        s0 = (pw - h0.abs() ** 2 - n0).clamp_min(.02 * pw).sqrt(); H = h0 + (0 if p < 2 else 1) * s0 * cn(g, n, 1) / NP ** .5 * 1.2; G = (pw - H.abs() ** 2 - n0).clamp_min(.02 * pw).sqrt() * torch.polar(torch.ones(n, 1), H.angle() + math.pi / 2 * ((p % 2) * .5 + .12 + .25 * (p // 2 % 2))); v = 4 * n0 + .1 * pw
        for i in range(K1): H, G = step(y[:, :e1], H, G, v); v = (v / 3).clamp_min(n0)
        C.append((score(y[:, :e1], H, G), H, G))
    sc = torch.stack([c[0] for c in C], 1); o = sc.argsort(1)[:, :S2]; HH, GG = torch.cat([c[1] for c in C], 1), torch.cat([c[2] for c in C], 1); best = None
    for j in range(S2):
        H, G = HH.gather(1, o[:, j:j + 1]), GG.gather(1, o[:, j:j + 1])
        for i in range(K2): H, G = step(y, H, G, torch.full((n, 1), n0))
        q = score(y, H, G); best = (q, H, G) if best is None else (torch.minimum(q, best[0]), torch.where((q < best[0])[:, None], H, best[1]), torch.where((q < best[0])[:, None], G, best[2]))
    return best[1], best[2]
cost = lambda P, K1, e1, S2, K2: 32 + 60 * (P * (K1 * e1 + e1 / 2) + S2 * (K2 + .5) * NR) / NR
class Net(torch.nn.Module):
    def __init__(s, H): super().__init__(); s.r = torch.nn.GRU(4, H, batch_first=True, bidirectional=True); s.o = torch.nn.Linear(2 * H, 2)
    def forward(s, y, x):
        h = simple(y, x)[1]; p = (y.abs() ** 2).mean(1, keepdim=True).sqrt(); z = y * h.conj() / h.abs() / p; k = torch.zeros(len(y), NR, 2); k[:, :NP] = torch.stack([Q[x[:, :NP]].real, Q[x[:, :NP]].imag], -1); return s.o(s.r(torch.cat([torch.stack([z.real, z.imag], -1), k], -1))[0])[:, NP:].reshape(len(y), -1)
if __name__ == '__main__':
    torch.set_num_threads(1); t0 = time.time(); ev = {r: blocks(1000, 20, r, torch.Generator().manual_seed(761000000 + r)) for r in (0, 5, 10)}
    if sys.argv[1] == 'em':
        n0 = .01
        for r, (c, x, y, b) in ev.items():
            print(r, 'simple', round(good(simple(y, x)[0], c)[0].float().mean().item(), 3), 'joint of nb.py', round(good(joint(y, x, n0), c)[0].float().mean().item(), 3), end=' ')
            for a in ((2, 4, 24, 1, 1), (4, 4, 24, 1, 1), (8, 4, 24, 1, 2), (8, 6, 48, 2, 3), (16, 6, 48, 4, 3)): h = joint2(y, x, n0, *a, torch.Generator().manual_seed(1)); print(a, round(cost(*a)), round(good(joint(y, x, n0, known=h), c)[0].float().mean().item(), 3), end=' | ')
            print(round(time.time() - t0), flush=True)
    else:
        H, steps, seed = map(int, sys.argv[2:5]); torch.manual_seed(seed); g = torch.Generator().manual_seed(762000000 + seed); n = Net(H); opt = torch.optim.Adam(n.parameters(), 4e-3)
        for i in range(1, steps + 1):
            for q in opt.param_groups: q['lr'] = 5e-3 * min(1, i / 100) * .5 * (1 + math.cos(math.pi * i / steps)) + 1e-5
            c, x, y, _ = blocks(256, 8 + 16 * torch.rand(256, generator=g), -3 + 16 * torch.rand(256, generator=g), g); t = torch.stack([x[:, NP:] // 2, x[:, NP:] % 2], -1).reshape(256, -1); l = torch.nn.functional.softplus(n(y, x) * (2. * t - 1)).mean(); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(), 1.); opt.step()
        with torch.no_grad(): print('network', H, steps, {r: round(good(n(y, x), c)[0].float().mean().item(), 3) for r, (c, x, y, b) in ev.items()}, 'mults', 6 * H * (H + 4) + 8 * H, round(time.time() - t0))
