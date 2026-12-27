"""Packets of the letter with imperfect alignment and noise estimate. The receivers are those of ../chip and ../redcap, unchanged; only the samples and the noise level they are told differ.
Model, exact for the 3GPP models, echo by echo, also for echoes that arrive after the prefix (measured channels: echoes taken as inside the prefix): OFDM symbols of T = 1/15 kHz with normal cyclic prefix (160 and 144 samples of 30.72 MHz); the device's window is aligned with its own cell; the other cell arrives tau later (tau < 0: earlier)
and its carrier is off by nu Hz; the device's own oscillator is off by mu Hz for both cells. Every element of the window is the integral over the parts of the (up to two) symbols of the other cell that overlap it, with all leakage between subcarriers.
win: if the other cell arrives first, the window starts with it (inside the own prefix) instead of with the own cell. noise: 'known'; a number s: the level the receiver is told is off by a uniform error of up to +- s dB; 'fixed': no estimate, always 15 dB below the total power."""
import sys, math; from pathlib import Path; HM = Path(__file__).resolve().parent; T3 = HM.parent; _s = sys.argv; sys.argv = ['x']; sys.path[:0] = [str(T3 / 'redcap'), str(T3 / 'chip'), str(T3), str(T3 / 'gpu')]
import numpy as np, torch, rx, rc, link; sys.argv = _s
T, FS = 1 / 15e3, 30.72e6; CP = np.array([(160 if l % 7 == 0 else 144) / FS for l in range(-1, 15)]); CP[0] = 144 / FS; ST = np.cumsum(CP + T) - T; ST -= ST[1]                        # start (after the prefix) of symbols -1 to 14; symbol 0 at time 0
Q = link.Q.numpy()
def mix(X, G, tau, nu, early=None):
    """early (n,): the window starts this much earlier, and the phases it causes are turned back. X (n, 16, K) symbols -1 to 14 on K tones, G (n, K) channel, tau, nu (n,) -> (n, 14, K) elements in the windows of symbols 0 to 13"""
    n, _, K = X.shape; k = np.arange(K) - (K - 1) / 2; o = np.zeros((n, 14, K), np.complex64); D = (k[:, None] - k[None]) * 15e3                                                             # tone sent - tone received
    XG = X * G[:, None]; early = np.zeros(n) if early is None else early
    for m in range(14):
        a0 = ST[m + 1] - early
        for l in (m, m + 1, m + 2):
            s = ST[l] + tau; lo, hi = np.maximum(a0, s - CP[l]), np.minimum(a0 + T, s + T); w = hi - lo; u = w > 1e-12
            if not u.any(): continue
            f = D[None] + nu[u, None, None]; c, W = ((lo + hi) / 2)[u, None, None], w[u, None, None]; ker = (W / T * np.sinc(f * W) * np.exp(2j * np.pi * (f * c)))                                 # integral of exp(j 2 pi f t)
            o[u, m] += np.einsum('nk,nkq->nq', XG[u, l] * np.exp(-2j * np.pi * k[None] * 15e3 * s[u, None]), ker) * np.exp(2j * np.pi * k[None] * 15e3 * ST[m + 1])
    return o
def through(X, ch, tau, nu, early):
    """all echoes of one cell; ch: (delays in s, gains (n, P)) or a measured response (n, K)"""
    if not isinstance(ch, tuple): return mix(X, ch, tau, nu, early)
    d, a = ch; K = X.shape[2]; k = np.arange(K) - (K - 1) / 2; E = np.exp(-2j * np.pi * d[:, None] * 15e3 * k[None]); t = tau[:, None] + d[None] + early[:, None]; ins = (t >= -1e-12) & (t <= CP[2] + 1e-12); y = mix(X, (a * ins) @ E, tau, nu, early)          # inside the prefix: only a rotation per tone
    for p in range(len(d)):
        u = ~ins[:, p]
        if u.any(): y[u] += mix(X[u], np.repeat(a[u, p][:, None], K, 1), tau[u] + d[p], nu[u], early[u])
    return y
def cells(kind, n, g, w):
    """two cells, drawn as in link.channel and rc.channel"""
    if kind.startswith('robot'): return [np.asarray(v) for v in (link.channel(kind, n, g) if w == 'nb' else rc.channel(kind, n, g))]
    d, p = link.PDP[kind] if w == 'nb' else (rc.TDL[kind]['delays'], rc.TDL[kind]['powers']); d = np.array(d) * 1e-9; p = 10 ** (np.array(p) / 10); p = p / p.sum(); return [(d, link.cn(g, n, len(p)).numpy() * p ** .5) for _ in range(2)]
def told(n0, how, r):
    """n0: true level over the block power"""
    return n0 if how == 'known' else np.full_like(n0, 10 ** -1.5) if how == 'fixed' else n0 * 10 ** (r.uniform(-how, how, (len(n0),) + (1,) * (n0.ndim - 1)) / 10)
_nre = np.array(link._n + [link._d[i] for i in link._p]); SCn = _nre[:, 1]
def nb(kind, n, seed, tau=0, nu=0, mu=0, noise='known', win=True, snr=None, sir=None):
    """tau in us, nu and mu in Hz: a number, or (lo, hi) for a uniform draw per block"""
    g = torch.Generator().manual_seed(seed); r = np.random.default_rng(seed); d = lambda v: r.uniform(*v, n) if isinstance(v, tuple) else np.full(n, float(v)); ta, nu, mu = d(tau) * 1e-6, d(nu), d(mu); ea = np.clip(-ta, 0, CP[2]) * win; snr = r.uniform(5, 25, n) if snr is None else np.full(n, float(snr)); sir = r.uniform(-3, 15, n) if sir is None else np.full(n, float(sir))
    c, b = link.encode(torch.randint(0, 2, (n, link.A), generator=g)); e = b.reshape(n, -1)[:, link.RM].reshape(n, 160, 2); x = torch.cat([torch.randint(0, 4, (n, 8), generator=g), 2 * e[..., 0] + e[..., 1]], 1).numpy(); h, q = cells(kind, n, g, 'nb')
    S = np.zeros((n, 16, 12), np.complex64); S[:, _nre[:, 0] + 1, _nre[:, 1]] = Q[x]; z = through(Q[r.integers(0, 4, (n, 16, 12))], q, ta, nu + mu, ea) * 10 ** (-sir[:, None, None] / 20)
    y = through(S, h, np.zeros(n), mu, ea) + z; y = y[:, _nre[:, 0], _nre[:, 1]] + 10 ** (-snr[:, None] / 20) * (r.normal(size=(n, 168)) + 1j * r.normal(size=(n, 168))) / 2 ** .5
    n0 = 10 ** (-snr / 10); p = (abs(y) ** 2).mean(1); Y, _ = rx.quant(torch.tensor(y), torch.tensor(n0)); N = np.maximum(np.round(told(n0 / p, noise, r) * 2 ** 20), 200).astype(np.int32)
    return dict(tau=ta * 1e6, nu=nu, mu=mu, chan=(h, q), Y=Y, K=x[:, :8].astype(np.uint8), N=N, R=np.round(r.normal(size=(n, 4, 4, 2)) / 2 ** .5 * 4096).astype(np.int16), C=c.numpy().astype(np.uint8).copy()), snr, sir
_dl = np.array([l for l in rc._sym for _ in range(72)]); NBL = np.stack([np.r_[[2] * 6, [11] * 6, _dl[rc.REI[b]]] for b in range(6)]); NBK = np.stack([12 * b + rc.SCI for b in range(6)])
assert all((rc._re[rc.REI[b], 1] == NBK[b, 12:]).all() and (rc._re[rc.REI[b], 0] == NBL[b, 12:]).all() for b in range(6))
def red(kind, n, seed, tau=0, nu=0, mu=0, noise='known', win=True, snr=None, sir=None):
    g = torch.Generator().manual_seed(seed); r = np.random.default_rng(seed); d = lambda v: r.uniform(*v, n) if isinstance(v, tuple) else np.full(n, float(v)); ta, nu, mu = d(tau) * 1e-6, d(nu), d(mu); ea = np.clip(-ta, 0, CP[2]) * win; snr = r.uniform(0, 20, n) if snr is None else np.full(n, float(snr)); sir = r.uniform(-3, 15, n) if sir is None else np.full(n, float(sir))
    a = r.integers(0, 2, (n, rc.INFO - 16)); c = np.c_[a, rc.crc16(a)]; w = rc.ldpc(c).reshape(n, -1); x = np.concatenate([r.integers(0, 4, (n, 6, 12)), 2 * w[:, rc.POS[:, ::2]] + w[:, rc.POS[:, 1::2]]], 2); h, u = cells(kind, n, g, 'rc'); at = lambda c, i: (c[0], c[1][i]) if isinstance(c, tuple) else c[i]
    S = np.zeros((n, 16, 72), np.complex64); S[:, NBL + 1, NBK] = Q[x]; z = np.concatenate([through(Q[r.integers(0, 4, (len(i), 16, 72))], at(u, i), ta[i], (nu + mu)[i], ea[i]) for i in np.array_split(np.arange(n), max(1, n // 50))]) * 10 ** (-sir[:, None, None] / 20)
    s = np.concatenate([through(S[i], at(h, i), np.zeros(len(i)), mu[i], ea[i]) for i in np.array_split(np.arange(n), max(1, n // 50))])
    y = (s + z)[:, NBL, NBK]; y = y + 10 ** (-snr[:, None, None] / 20) * (r.normal(size=y.shape) + 1j * r.normal(size=y.shape)) / 2 ** .5; p = (abs(y) ** 2).mean(2, keepdims=True); v = np.stack([(y / p ** .5).real, (y / p ** .5).imag], -1).clip(-7.9, 7.9)
    return dict(tau=ta * 1e6, nu=nu, mu=mu, chan=(h, u), Y=np.round(v * 4096).astype(np.int16), K=x[:, :, :12].astype(np.uint8), N=np.maximum(np.round(told(10 ** (-snr[:, None] / 10) / p[:, :, 0], noise, r) * 2 ** 20), 200).astype(np.int32), R=np.round(r.normal(size=(n, 1, 6, 4, 2)) / 2 ** .5 * 4096).astype(np.int16), C=c.astype(np.uint8)), snr, sir
make = dict(nb=nb, rc=red)
