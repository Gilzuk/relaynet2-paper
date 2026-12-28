"""Online training of the 10-unit receiver from known packets of its site. See SEARCH.md, "Online training"."""
import sys, time, math, copy
import torch, gru
from gru import *
TAPS = dict(trained=((.3, .7), (.2, .5)), strong=((.7, 1.), (.5, .9)))
def site(kind, n, snr, sir, seed):
    """n frames of a site: a new channel in every frame, drawn from the range of taps of this kind"""
    g = torch.Generator(DEV).manual_seed(seed); (a, b), (c, d) = TAPS[kind]; old = gru.taps
    def taps(m, g): u = lambda x, y: x + (y - x) * torch.rand(m, 1, device=DEV, generator=g); h = torch.cat([torch.ones(m, 1, device=DEV), u(a, b), u(c, d)], 1); return h / h.norm(dim=1, keepdim=True)
    gru.taps = taps; r = gru.simulate(n, torch.full((n, 1), float(snr), device=DEV), torch.full((n, 1), float(sir), device=DEV), g); gru.taps = old; return r
def bits(net, z, s): return (nn.functional.softplus(-net(z, s)[:, K:K + M] * s[:, K:K + M])).sum(1)
def adapt(net, s, z, lr=3e-3, steps=600, batch=64, seed=0, every=25):
    """fine-tunes a copy on known packets; one packet in five is held out and picks the step to keep (step 0: the old weights). Signs of the data and of Q are flipped at random, which the channel allows."""
    g = torch.Generator().manual_seed(seed); n = len(s); h = max(8, n // 5); sv, zv, st, zt = s[:h], z[:h], s[h:], z[h:]; net = copy.deepcopy(net).train(); opt = torch.optim.Adam(net.parameters(), lr)
    score = lambda: bits(net, zv, sv).mean().item()
    with torch.no_grad(): best = (score(), 0, copy.deepcopy(net.state_dict()))
    for i in range(1, steps + 1):
        for q in opt.param_groups: q['lr'] = lr * .5 * (1 + math.cos(math.pi * i / steps)) + 1e-5
        j = torch.randint(0, len(st), (min(batch, len(st)),), generator=g); f = 2. * torch.randint(0, 2, (len(j), 1), generator=g) - 1; q = 2. * torch.randint(0, 2, (len(j), 1), generator=g) - 1; zz = zt[j] * torch.stack([f, f * q], 2); loss = bits(net, zz, st[j] * f).mean() / M
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if i % every == 0:
            with torch.no_grad(): v = score()
            if v < best[0]: best = (v, i, copy.deepcopy(net.state_dict()))
    net.load_state_dict(best[2]); return net.eval(), best[1]
def ok(net, s, z): e = gru.errors(net, z, s).float(); return (e == 0).float().mean().item(), e.mean().item() / M
if __name__ == '__main__':
    torch.set_num_threads(1); start = sys.argv[1]; t0 = time.time(); f = dict(narrow='gru/h10_s1.pt', wide='gru_wide/h10_s11.pt'); torch.manual_seed(0); net = Net(10) if start == 'scratch' else gru.load(HERE / f[start]); sv, zv = site('strong', 3000, 20, 8, 710000001); S, Z = site('strong', 4096, 20, 8, 710000002); print(start, 'before', *[round(x, 4) for x in ok(net, sv, zv)], flush=True)
    for n in (64, 256, 1024, 4096):
        for lr in (1e-3, 5e-3): a, k = adapt(net, S[:n], Z[:n], lr); print(start, n, lr, 'kept step', k, *[round(x, 4) for x in ok(a, sv, zv)], round(time.time() - t0), flush=True)
