"""As sel_data.py, with two peeks: fa, after the short searches of a joint attempt (before the two passes over the whole block): fit of the best start, distance to the second best, both powers, angle; fd, after the first of three rounds of the tail-biting decoder:
metric over the sum of reliabilities, lead over the second best state and over the mean, does the best path end in the state it started from. python peek_data.py OUT SEED BLOCKS CHANNEL"""
from sel_data import *
PV = torch.tensor([[((ns & 31) << 1) | l for l in (0, 1)] for ns in range(64)]); OV = OUT[PV, (torch.arange(64) >> 5)[:, None]]
def look(L):
    n = len(L); x = torch.zeros(n, 3 * KB); x[:, RM] = L; x = x.reshape(n, 3, KB); M = torch.zeros(n, 64); s = torch.arange(64).expand(n, 64)
    for t in range(KB): M, k = (M[:, PV] + torch.einsum('nc,skc->nsk', x[:, :, t], OV)).max(2); s = s.gather(1, PV[torch.arange(64), k] if False else torch.where(k == 0, PV[:, 0], PV[:, 1]))
    T, i = M.topk(2, 1); a = L.abs(); return torch.stack([T[:, 0] / a.sum(1), (T[:, 0] - T[:, 1]) / a.mean(1), (T[:, 0] - M.mean(1)) / a.mean(1), (s.gather(1, i[:, :1])[:, 0] == i[:, 0]).float(), db(a.mean(1))], 1)
def joint4(y, x, n0, g, P=4, K1=4, e1=32, K2=2):
    n = len(y); h0 = pilots(y, x, n0); pw = mn(y.abs() ** 2); N0 = n0[:, None]; SS, TH = [], []                            # joint3 of link.py, with the scores of all starts kept
    for p in range(P):
        s0 = (pw - h0[:, :1].abs() ** 2 - N0).clamp_min(.02 * pw).sqrt(); a = h0[:, :1] + (p >= 2) * s0 * cn(g, n, 1) * .42; b = (pw - a.abs() ** 2 - N0).clamp_min(.02 * pw).sqrt() * torch.polar(torch.ones(n, 1), a.angle() + math.pi / 2 * ((p % 2) * .5 + .12 + .25 * (p // 2 % 2))); th = torch.cat([a, .5 * h0[:, 1:], b, 0 * h0[:, 1:]], 1); v = 4 * N0 + .1 * pw
        for i in range(K1): th = em(y, x, th, v, n0, e1); v = (v / 3).clamp_min(N0)
        SS.append(dist3(y[:, :e1], x, th[:, :D_] @ BA[:e1].T, th[:, D_:] @ BA[:e1].T).min(2)[0].sum(1)); TH.append(th)
    q, o = torch.stack(SS, 1).sort(1); th = torch.stack(TH, 1)[torch.arange(n), o[:, 0]]; H, G = th[:, :D_] @ BA.T, th[:, D_:] @ BA.T; t = mn(H.conj() * G).angle() % (math.pi / 2)
    fa = torch.cat([db(q[:, :1] / e1 / N0), db((q[:, 1:2] - q[:, :1]) / e1 / N0 + .01), db(mn(H.abs() ** 2) / N0), db(mn(G.abs() ** 2) / N0), (t - math.pi / 4).abs(), db(mn((dist3(y[:, e1:64], x * 0 - 1, H[:, e1:64], G[:, e1:64]) if False else ((y[:, e1:64, None] - H[:, e1:64, None] * X16 - G[:, e1:64, None] * Z16).abs() ** 2)).min(2)[0]) / N0)], 1)
    for i in range(K2): th = em(y, x, th, N0, n0, NR)
    H, G = th[:, :D_] @ BA.T, th[:, D_:] @ BA.T; return (*soft(y, x, H, G, n0), H, G, fa)
def make4(kind, n, seed, tries=4):
    g = torch.Generator().manual_seed(seed); snr = 5 + 20 * torch.rand(n, generator=g); sir = -3 + 18 * torch.rand(n, generator=g); c, x, y, *_ = blocks3(kind, n, snr, sir, g); n0 = 10 ** (-snr / 10); L, H, _ = simple3(y, x, n0); F1 = f1(y, x, H, n0); r, fd, F2, FA = [good(L, c)[0]], [look(L)], [], []
    for k in range(tries): L, res, H, G, a = joint4(y, x, n0, g); F2.append(f2(res, H, G, L, n0)); FA.append(a); fd.append(look(L)); r.append(good(L, c)[0])
    return dict(f1=F1.numpy(), f2=torch.stack(F2, 1).numpy(), fa=torch.stack(FA, 1).numpy(), fd=torch.stack(fd, 1).numpy(), ok=torch.stack(r, 1).numpy())
if __name__ == '__main__':
    torch.set_num_threads(1); out, seed, n, kind = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; t0 = time.time(); P = [make4(kind, 1000, seed * 1000 + i) for i in range(n // 1000)]; np.savez_compressed(out, **{k: np.concatenate([p[k] for p in P]) for k in P[0]}); print(out, n, round(time.time() - t0), 's', flush=True)
