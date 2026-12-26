"""Packets over channels measured by a robot at ARENA2036 (DICHASUS CA02, 200 points of one route; see ../transfer200/FIELD.md). Library for robot_test.py; see PROTOCOL.md, part "Robot route".
The link of gru.py with both responses measured: the wanted link and the interferer come from different points of the route. 10 Msymbol/s, strongest tap at delay 0, delays -12 to 40 symbols, unit energy per point.
Symbols, common phases, saturation (A = 1.2, on the complex envelope), noise and SIR are simulated."""
import sys, math, time, copy
import numpy as np, torch, gru
from gru import K, M, T, HERE
TAPS = HERE / 'robot_taps.npy'                          # made by responses(), so that a machine without the CA02 file can train
def responses():
    if TAPS.exists(): return torch.tensor(np.load(TAPS))
    src = (HERE.parent / 'transfer200/ca02_replay.py').read_text(); ns = {'np': np}; exec(src[src.index('def response(H)'):src.index('def block(b)')], ns)   # the paper's own projection to symbol rate
    h = np.array([ns['response'](x) for x in np.load(HERE.parent / 'transfer200/ca02_subset.npz')['csi']])[:, ::-1][:, :53].copy(); h = (h / np.linalg.norm(h, axis=1)[:, None]).astype(np.complex64); np.save(TAPS, h); return torch.tensor(h)
R = responses(); PRE = 12; NF = 256; DEV = gru.DEV; HF = torch.fft.fft(R, NF).to(DEV)
def through(s, i): return torch.fft.ifft(torch.fft.fft(s.to(torch.complex64), NF) * HF[i])[:, PRE:PRE + T]
def packets(n, snr, sir, pool, g, own=None):
    """n packets; snr, sir: numbers or tensors (n,1); pool: route points allowed; own: point of the wanted link for each packet"""
    ph = lambda: torch.polar(torch.ones(n, 1, device=DEV), 2 * math.pi * torch.rand(n, 1, device=DEV, generator=g)); bits = lambda: 2. * torch.randint(0, 2, (n, T), device=DEV, generator=g) - 1; pool = torch.as_tensor(pool, device=DEV); t = lambda x: torch.full((n, 1), float(x), device=DEV) if not torch.is_tensor(x) else x
    a = torch.randint(0, len(pool), (n,), device=DEV, generator=g); b = (a + 1 + torch.randint(0, len(pool) - 1, (n,), device=DEV, generator=g)) % len(pool); a, b = pool[a], pool[b]
    if own is not None: a = torch.as_tensor(own, device=DEV); b = torch.where(b == a, pool[(torch.searchsorted(pool, a) + 1) % len(pool)], b)
    s = bits(); u = through(s, a); y = ph() * u / torch.sqrt(1 + (u.abs() / 1.2) ** 2) + (.5 * 10 ** (-t(snr) / 10)).sqrt() * torch.complex(torch.randn(n, T, device=DEV, generator=g), torch.randn(n, T, device=DEV, generator=g)) + 10 ** (-t(sir) / 20) * ph() * through(bits(), b)
    return s, gru.rotate(y, s), a
def tune(net, pool, steps, seed, lr=3e-3, batch=512, log=None):
    """further training of a network on packets over the given route points, same loss and SNR and SIR ranges as gru.train"""
    g = torch.Generator(DEV).manual_seed(720000000 + seed); net = copy.deepcopy(net).to(DEV).train(); opt = torch.optim.Adam(net.parameters(), lr); c = lambda p: torch.rand(batch, 1, device=DEV, generator=g) < p; u = lambda a, b: a + (b - a) * torch.rand(batch, 1, device=DEV, generator=g)
    for i in range(1, steps + 1):
        for q in opt.param_groups: q['lr'] = lr * min(1, i / 100) * .5 * (1 + math.cos(math.pi * i / steps)) + 1e-5
        s, z, _ = packets(batch, torch.where(c(.7), u(14, 26), u(0, 26)), torch.where(c(.5), u(2, 12), u(2, 22)), pool, g); l = torch.nn.functional.softplus(-net(z, s)[:, K:K + M] * s[:, K:K + M]).sum(1); loss = l.mean() / M if i <= .6 * steps else (1 - torch.exp(-l)).mean() + .2 * l.mean() / M
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if log and i % (steps // 4) == 0: log(i, flush=True)
    return net.eval()
if __name__ == '__main__':
    # python robot.py SEED STEPS BATCH OUT: further training of gru/h10_s{SEED}.pt on the first half of the route
    q, steps, batch = map(int, sys.argv[1:4]); torch.set_num_threads(1) if DEV == 'cpu' else None; t0 = time.time(); net = tune(gru.load(HERE / f'gru/h10_s{q}.pt'), np.arange(100), steps, q, batch=batch, log=lambda *a, **k: print(*a, round(time.time() - t0), **k))
    f = HERE / sys.argv[4]; f.parent.mkdir(exist_ok=True); torch.save({k: v.cpu() for k, v in net.state_dict().items()}, f)
