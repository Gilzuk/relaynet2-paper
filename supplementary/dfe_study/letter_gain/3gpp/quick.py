"""Network as quick decoder: one look at the block gives the channel of both cells, REF steps of the usual refinement follow, then the detector for the two signals. It replaces the random starts of joint3 (link.py). Trained end to end on the data bits (no channel labels),
on EPA, ETU and the first half of the robot route. python quick.py HIDDEN POOL ELEMENTS REF STEPS SEED OUT -> comparison on development blocks. Work in multiplications per block: network, plus about 90 per element and refinement step, plus the detector (32 per element)."""
import sys; from link import *
class Quick(torch.nn.Module):
    """per element: rotated, scaled sample, its square and fourth power, position, known symbol removed for references -> H units -> POOL averages; then POOL + pilot values -> 2 x 3 complex channel values"""
    def __init__(s, H, P, E, R): super().__init__(); s.E, s.R = E, R; s.a = torch.nn.Sequential(torch.nn.Linear(9, H), torch.nn.Tanh(), torch.nn.Linear(H, P)); s.b = torch.nn.Sequential(torch.nn.Linear(P + 10, 2 * H), torch.nn.Tanh(), torch.nn.Linear(2 * H, H), torch.nn.Tanh(), torch.nn.Linear(H, 12))
    def forward(s, y, x, n0):
        h = pilots(y, x, n0); p = (y.abs() ** 2).mean(1, keepdim=True).sqrt(); u = h[:, :1].conj() / h[:, :1].abs(); z = (y * u / p)[:, NP:NP + s.E]; k = KA[NP:NP + s.E].expand(len(y), -1); z2, z4 = z ** 2, z ** 4 / (1 + z.abs() ** 3)
        f = s.a(torch.stack([z.real, z.imag, z2.real, z2.imag, z4.real, z4.imag, z.abs() ** 2, k, k * z.abs() ** 2], -1)).mean(1); r = (y[:, :NP] * Q[x[:, :NP]].conj() * u / p); q = h * u / p
        o = s.b(torch.cat([f, q.real, q.imag, (r.abs() ** 2).mean(1, keepdim=True), (z.abs() ** 4).mean(1, keepdim=True), torch.log10(n0[:, None] / p ** 2), h[:, :1].abs() / p], 1)); d = torch.complex(o[:, :6], o[:, 6:]) * p * u.conj(); th = torch.cat([h * torch.tensor([1., .5, .5]) + d[:, :3], d[:, 3:]], 1)
        for i in range(s.R): th = em(y, x, th, n0[:, None] * (3. if i + 1 < s.R else 1.), n0, NR)
        return th[:, :D_] @ BA.T, th[:, D_:] @ BA.T
    def mults(s): n = lambda m: sum(l.weight.numel() for l in m if hasattr(l, 'weight')); return n(s.a) * s.E + n(s.b) + 20 * s.E
def draw(n, g):
    P = [blocks3(k, n, 5 + 20 * torch.rand(n, generator=g), -3 + 18 * torch.rand(n, generator=g), g) for k in ('EPA', 'ETU', 'robot0')]; return P
if __name__ == '__main__':
    torch.set_num_threads(1); H, P, E, R, steps, seed = map(int, sys.argv[1:7]); torch.manual_seed(seed); g = torch.Generator().manual_seed(820000000 + seed); n = Quick(H, P, E, R); opt = torch.optim.Adam(n.parameters(), 3e-3); t0 = time.time()
    for i in range(1, steps + 1):
        for q in opt.param_groups: q['lr'] = 3e-3 * min(1, i / 50) * .5 * (1 + math.cos(math.pi * i / steps)) + 1e-5
        m = 85; loss = 0; snr = 5 + 20 * torch.rand(m, generator=g); k = ('EPA', 'ETU', 'robot0')[i % 3]; c, x, y, *_ = blocks3(k, 3 * m, snr := 5 + 20 * torch.rand(3 * m, generator=g), -3 + 18 * torch.rand(3 * m, generator=g), g); n0 = 10 ** (-snr / 10); HH, GG = n(y, x, n0); L = soft(y, x, HH, GG, n0)[0].clamp(-30, 30); t = torch.stack([x[:, NP:] // 2, x[:, NP:] % 2], -1).reshape(3 * m, -1)
        l = torch.nn.functional.softplus(L * (2. * t - 1)).mean(); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(), 1.); opt.step()
        if i in (steps // 4, steps // 2, 3 * steps // 4): print(i, round(l.item(), 3), round(time.time() - t0), flush=True)
    torch.save(n.state_dict(), sys.argv[7]); work = n.mults() + (90 * R + 32) * NR; tot = {}
    with torch.no_grad():
        for k in ('EPA', 'ETU', 'robot0'):
            for sir in (0, 5, 10):
                gg = torch.Generator().manual_seed(821000000 + sir); c, x, y, *_ = blocks3(k, 1000, 20, sir, gg); n0 = torch.full((1000,), .01); q = lambda L: good(L, c)[0].float().mean().item(); tot.setdefault('network', []).append(q(soft(y, x, *n(y, x, n0), n0)[0])); tot.setdefault('simple', []).append(q(simple3(y, x, n0)[0]))
                for a in ((1, 2), (2, 4), (4, 4)): tot.setdefault(f'search {a[0]} starts', []).append(q(joint3(y, x, n0, gg, P=a[0], K1=a[1])[0]))
    print('network', sys.argv[1:7], 'mults/block', work, 'searches', {a: (90 * (a * b * 32 + 2 * NR) + 32 * NR) for a, b in ((1, 2), (2, 4), (4, 4))}); [print(a.ljust(16), np.round(v, 3), 'mean %.4f' % np.mean(v)) for a, v in tot.items()]; print(round(time.time() - t0), 's')
