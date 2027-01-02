"""How the device measures the time and frequency offset of the other cell, from the synchronization signals that both cells send at the same moment (aligned cells).
RedCap: SS/PBCH block, TS 38.211 7.4.2, 7.4.3 (PSS, SSS, DM-RS of the PBCH; 240 subcarriers, 4 symbols). NB-IoT: NSSS, TS 36.211 10.2.7.2 (12 subcarriers, 11 symbols). Table 10.2.7.2.1-1 of TS 36.211 in nsss_b.json.
Signal: sampled waveform of both cells with every echo at its true delay, the symbols before and after filled with data, both carrier offsets, noise. The device knows the identities of both cells (its own from the initial access, the other from 'search') and the whole block of its own cell (it has decoded the PBCH), but not the PBCH of the other cell.
Steps: estimate the own channel, take the own signal away, correlate with the known elements of the other cell on a grid of delays, combine the symbols for every trial frequency, add the powers of all bursts; best frequency, and mean delay of the profile there. The frequency of the own cell is measured in the same way and taken off.
Channel: the device stands still ('static': the channel of the packet, seen in another part of the band) or 'fresh': a new fading draw in every burst (3GPP models only)."""
from recv import *; import json
DF = 15e3; OS = dict(nb=128, rc=256); KT = dict(nb=12, rc=240)
def gold(c, n):
    a = np.zeros((len(c), n + 1631), np.uint8); b = a.copy(); a[:, 0] = 1; b[:, :31] = (np.asarray(c)[:, None] >> np.arange(31)) & 1
    for i in range(n + 1600): a[:, i + 31] = a[:, i + 3] ^ a[:, i]; b[:, i + 31] = b[:, i + 3] ^ b[:, i + 2] ^ b[:, i + 1] ^ b[:, i]
    return a[:, 1600:1600 + n] ^ b[:, 1600:1600 + n]
def mseq(t, init):
    x = list(init)
    for i in range(120): x.append(x[i + t] ^ x[i])
    return np.array(x)
XP, X0, X1 = mseq(4, [0, 1, 1, 0, 1, 1, 1]), mseq(4, [1, 0, 0, 0, 0, 0, 0]), mseq(1, [1, 0, 0, 0, 0, 0, 0]); HB = np.array(json.load(open(HM / 'nsss_b.json')))
def pss(N): return 1. - 2 * XP[(np.arange(127) + 43 * (N % 3)[:, None]) % 127]
def sss(N): N1, N2 = N // 3, N % 3; m = np.arange(127); return (1. - 2 * X0[(m + (15 * (N1 // 112) + 5 * N2)[:, None]) % 127]) * (1 - 2 * X1[(m + (N1 % 112)[:, None]) % 127])
def nsss(N, nf):
    n = np.arange(132); u = N % 126 + 3; m = n % 131; return HB[N // 126][:, n % 128] * np.exp(-2j * np.pi * (33 / 132 * ((nf // 2) % 4))[:, None] * n) * np.exp(-1j * np.pi * u[:, None] * m * (m + 1) / 131)
def grid(w, N, nf, r, n, B):
    """-> elements (n, B, symbols, tones) of one cell, and which of them the device knows of the other cell (n, symbols, tones)"""
    q = lambda *s: Q[r.integers(0, 4, s)]
    if w == 'nb': L = 11; X = q(n, B, L + 2, 12); X[:, :, 1:-1] = nsss(N, nf).reshape(n, 1, 11, 12); X[:, :, -1] = q(n, B, 12); return X, np.ones((n, 11, 12), bool)
    X = q(n, B, 6, 240); k = np.zeros((n, 4, 240), bool); X[:, :, 1] = 0; X[:, :, 1, 56:183] = pss(N)[:, None]; X[:, :, 3, 48:192] = 0; X[:, :, 3, 56:183] = sss(N)[:, None]; k[:, 0, 56:183] = k[:, 2, 56:183] = True
    c = gold(2 ** 11 * (N // 4 + 1) + 2 ** 6 + N % 4, 288); d = ((1 - 2. * c[:, ::2]) + 1j * (1 - 2. * c[:, 1::2])) / 2 ** .5; v = N % 4                                  # block index 0, first half-frame
    P = np.array([(1, 4 * i) for i in range(60)] + [(2, 4 * i) for i in range(12)] + [(2, 192 + 4 * i) for i in range(12)] + [(3, 4 * i) for i in range(60)])
    for j in range(4): u = np.flatnonzero(v == j); X[np.ix_(u, range(B))][..., 0, 0]; X[u[:, None, None], np.arange(B)[None, :, None], P[:, 0] + 1, P[:, 1] + j] = d[u][:, None]; k[u[:, None], P[:, 0], P[:, 1] + j] = True
    return X, k
def wave(w, X, H, tau, nu):
    """X (n, B, L + 2, K) -> samples (n, B, S). H(f): (n, 1 or B, F) response at the FFT frequencies; tau (n,) s, nu (n,) Hz"""
    n, B, L, K = X.shape; M = OS[w]; cp = M * 144 // 2048; k = np.arange(K) - K // 2; Z = np.zeros((n, B, L, M), np.complex64); Z[..., k % M] = X; t = np.fft.ifft(Z, axis=-1).astype(np.complex64) * M; t = np.concatenate([t[..., -cp:], t], -1).reshape(n, B, -1); F = 2048; s = np.zeros((n, B, F), np.complex64); s[..., 200:200 + t.shape[2]] = t
    f = np.fft.fftfreq(F, 1 / (M * DF)); s = np.fft.ifft(np.fft.fft(s, axis=-1) * H * np.exp(-2j * np.pi * f * tau[:, None])[:, None], axis=-1); return (s * np.exp(2j * np.pi * nu[:, None] * (np.arange(F) - 200) / (M * DF))[:, None]).astype(np.complex64)
def demod(w, s, L, K):
    M = OS[w]; cp = M * 144 // 2048; k = np.arange(K) - K // 2; return np.stack([np.fft.fft(s[..., 200 + (l + 1) * (M + cp) + cp:][..., :M], axis=-1)[..., k % M] / M for l in range(L)], 2)
def response(w, kind, ch, n, B, r, fresh, pt=None):
    """response of one cell around the centre of the block, at the FFT frequencies"""
    f = np.fft.fftfreq(2048, 1 / (OS[w] * DF))
    if kind.startswith('robot'):
        R = link.ROBOT.numpy(); c = r.uniform(110, 910, n)[:, None] + f / (50e6 / 1024); c = np.clip(c, 0, 1022); i = c.astype(int); u = c - i; return (R[pt[:, None], i] * (1 - u) + R[pt[:, None], i + 1] * u)[:, None]
    d, a = ch
    if fresh: a = (r.normal(size=(n, B, len(d))) + 1j * r.normal(size=(n, B, len(d)))) / 2 ** .5 * np.sqrt((abs(a) ** 2).mean(0))
    else: a = (a * np.exp(-2j * np.pi * d * r.uniform(-5e6, 5e6, (n, 1))))[:, None]
    return a @ np.exp(-2j * np.pi * d[:, None] * f)
PAIR = dict(nb=1, rc=np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]]))          # RedCap: only symbols on the same tones are compared (PSS with SSS, pilots with pilots); others would turn echoes into a frequency error
GD = dict(nb=np.arange(-9, 14.1, .25) * 1e-6, rc=np.arange(-6, 12.1, .13) * 1e-6); GN = np.arange(-600, 601, 10.)
def track(w, Y, X, k, dl, spread):
    """Y (n, B, L, K) received, X known elements, k which -> profile over delays and frequency: (delay s, frequency Hz, peak over floor)"""
    n, B, L, K = Y.shape; t = np.arange(L) * (OS[w] * (1 + 144 / 2048)) / (OS[w] * DF); q = np.arange(K) - K // 2; E = np.exp(2j * np.pi * q[:, None] * DF * dl).astype(np.complex64); C = ((Y * X.conj()) * k[:, None]) @ E                             # (n, B, L, D)
    A = np.exp(-2j * np.pi * GN[:, None] * t).astype(np.complex64); Mx = np.einsum('nbld,nbmd->ndlm', C, C.conj()); i = np.arange(L); Mx[:, :, i, i] = 0; Mx = Mx * PAIR[w]; J = np.einsum('fl,ndlm,fm->nfd', A, Mx, A.conj(), optimize=True).real; J = J.astype(np.float64)
    u = np.arange(n); j = J.reshape(n, -1).argmax(1); fi, di = j // len(dl), j % len(dl); g = J[u, :, di]
    if spread: p = J[u, fi]; keep = (p > spread * p[u, di][:, None]) & (abs(dl - dl[di][:, None]) < 3e-6); g = (J * keep[:, None]).sum(2); fi = g.argmax(1)                         # frequency from all strong echoes, not only the strongest
    fc = np.clip(fi, 1, len(GN) - 2); a, b, c = g[u, fc - 1], g[u, fc], g[u, fc + 1]; h = a - 2 * b + c; fr = GN[fc] + 10 * np.clip(.5 * (a - c) / np.where(h == 0, 1, h), -1, 1)
    p = J[u, fi]; di = np.where(p[u, di] > 0, di, p.argmax(1)); m = p[u, di][:, None]
    if spread: z = np.where((p > spread * m) & (abs(dl - dl[di][:, None]) < 3e-6), p, 0); de = (z * dl).sum(1) / z.sum(1)
    else: dc = np.clip(di, 1, len(dl) - 2); a, b, c = p[u, dc - 1], p[u, dc], p[u, dc + 1]; de = dl[dc] + (dl[1] - dl[0]) * np.clip(.5 * (a - c) / (a - 2 * b + c + 1e-30), -1, 1)
    return de, fr, m[:, 0] / (np.median(abs(p), 1) + 1e-30)
def own(w, Y, Xs, use, ridge):
    """channel of a known signal from the elements 'use' (n, L, K): least squares on delays -1 to 6 us"""
    K = Y.shape[3]; q = np.arange(K) - K // 2; d = np.arange(-1, 6.01, 1e6 / (K * DF)) * 1e-6 if w == 'rc' else np.array([0, 2.5, 5]) * 1e-6; E = np.exp(-2j * np.pi * q[:, None] * DF * d); u = use[:, None]; num = (Y * Xs.conj() * u).sum(2); den = ((abs(Xs) ** 2) * u).sum(2)
    G = np.einsum('kd,nbk,ke->nbde', E.conj(), den, E, optimize=True) + ridge * den.sum(2)[..., None, None] * np.eye(len(d)); return np.linalg.solve(G, (num @ E.conj())[..., None])[..., 0] @ E.T
ALL = {}
def search(w, Z, Ns, nf):
    """identity of the other cell from Z (n, B, L, K), the own signal taken away: largest power over all other identities and a grid of delays (NB-IoT: and frequencies), added over the bursts. RedCap: PSS and SSS. NB-IoT: NSSS, the frame number is the same in both cells"""
    n, B = Z.shape[:2]; q = np.arange(KT[w]) - KT[w] // 2; out = np.zeros(n, int)
    if w not in ALL: I = np.arange(1008 if w == 'rc' else 504); ALL[w] = (sss(I).T.astype(np.float32), pss(np.arange(3)).T.astype(np.float32)) if w == 'rc' else [nsss(I, np.full(504, 2 * j)).conj().T.astype(np.complex64) for j in range(4)]
    if w == 'rc':
        E = np.exp(2j * np.pi * DF * q[56:183] * (np.arange(-5, 6.6, .25) * 1e-6)[:, None]).astype(np.complex64)
        for i in range(n): P = [((Z[i, :, l, 56:183].astype(np.complex64)[None] * E[:, None]).reshape(-1, 127), m) for l, m in ((2, ALL[w][0]), (0, ALL[w][1]))]; J, G = (((z.real @ m) ** 2 + (z.imag @ m) ** 2).reshape(len(E), B, -1).sum(1) for z, m in P); J = J + np.tile(G, 336); J[:, Ns[i]] = 0; out[i] = J.max(0).argmax()
    else:
        t = np.arange(11) * (1 + 144 / 2048) / DF; E = np.stack([(np.exp(-2j * np.pi * f * t)[:, None] * np.exp(2j * np.pi * DF * q * d)).ravel() for f in np.arange(-450, 451, 150) for d in np.arange(-4, 7.1, 1.5) * 1e-6]).astype(np.complex64)
        for i in range(n): z = (Z[i].reshape(1, B, 132).astype(np.complex64) * E[:, None]).reshape(-1, 132); J = (abs(z @ ALL[w][(nf[i] // 2) % 4]) ** 2).reshape(len(E), B, -1).sum(1); J[:, Ns[i]] = 0; out[i] = J.max(0).argmax()
    return out
def measure(w, kind, seed, tau, nu, mu, snr, sir, chans, pts, bursts=16, find=True, fresh=False, spread=.25, passes=3, ridge=1e-3, lim=(5.5e-6, 450)):
    """tau us, nu, mu Hz: truth; -> believed tau (us), nu (Hz), quality, identity found"""
    n = len(tau); r = np.random.default_rng(seed); top = 1008 if w == 'rc' else 504; Ns = r.integers(0, top, n); Nn = (Ns + r.integers(1, top, n)) % top; nf = 2 * r.integers(0, 4, n); L = 4 if w == 'rc' else 11; K = KT[w]
    Xs, ks = grid(w, Ns, nf, r, n, bursts); Xn, kn = grid(w, Nn, nf, r, n, bursts); A = 10 ** (-sir / 20)
    y = wave(w, Xs, response(w, kind, chans and chans[0], n, bursts, r, fresh, pts and pts[0]), np.zeros(n), mu) + A[:, None, None] * wave(w, Xn, response(w, kind, chans and chans[1], n, bursts, r, fresh, pts and pts[1]), tau * 1e-6, nu + mu)
    Y = demod(w, y, L, K); Y = Y + (10 ** (-snr / 20) / 2 ** .5)[:, None, None, None] * (r.normal(size=Y.shape) + 1j * r.normal(size=Y.shape)); Xs, Xn = Xs[:, :, 1:L + 1], Xn[:, :, 1:L + 1]; use = np.ones((n, L, K), bool); true = Nn
    if w == 'rc': use[:, 0] = False                                                                                                           # the own cell is measured without its PSS: every third neighbour sends the same one
    t = np.arange(L) * (1 + 144 / 2048) / DF; O = 0; q = np.arange(K) - K // 2; turn = lambda f: np.exp(2j * np.pi * (f[:, None] * t)[:, None, :, None])
    if find:
        fs = track(w, Y, Xs, use, GD[w], spread)[1]; R = turn(fs); Nn = search(w, (Y - own(w, Y * R.conj(), Xs, use, ridge)[:, :, None] * Xs * R) * R.conj(), Ns, nf); Xn, kn = grid(w, Nn, nf, r, n, bursts); Xn = Xn[:, :, 1:L + 1]
    kk = kn
    for _ in range(passes):                                                                                                                   # O: known part of the other cell, taken away before the own cell is measured again
        fs = track(w, Y - O, Xs, use, GD[w], spread)[1]; R = turn(fs); Z1 = Y - own(w, (Y - O) * R.conj(), Xs, use, ridge)[:, :, None] * Xs * R; de, fr, qu = track(w, Z1, Xn, kk, GD[w], spread)
        P = turn(fr); sh = np.exp(-2j * np.pi * q * DF * de[:, None])[:, None, None]; O = own(w, Z1 * P.conj() * sh.conj(), Xn, kk, ridge)[:, :, None] * sh * Xn * kk[:, None] * P
    return np.clip(de * 1e6, -lim[0] * 1e6, lim[0] * 1e6 + 3), np.clip(fr - fs, -lim[1], lim[1]), qu, Nn == true
def points(kind, n, seed, w):
    """points of the robot route behind the packets of imp.make with this seed: the same first draws of the generator"""
    g = torch.Generator().manual_seed(seed); 
    if w == 'nb': torch.randint(0, 2, (n, link.A), generator=g); torch.randint(0, 4, (n, 8), generator=g)
    a = torch.randint(0, 100, (n,), generator=g); b = (a + torch.randint(1, 100, (n,), generator=g)) % 100; return [v.numpy() + 100 * int(kind[-1]) for v in (a, b)]
def believed(w, kind, s, seed, snr, sir, chunk=50, **o):
    """offsets as the device measures them for the packets s = imp.make[w](kind, n, seed)"""
    n = len(s['tau']); rob = kind.startswith('robot'); pt = points(kind, n, seed, w) if rob else None; R = []
    if rob and link.ROBOT is None: link.ROBOT = link.robot()
    for j, i in enumerate(np.array_split(np.arange(n), max(1, n // chunk))): c = None if rob else [(d, np.asarray(a)[i]) for d, a in s['chan']]; R.append(measure(w, kind, [seed, j, 77], s['tau'][i], s['nu'][i], s['mu'][i], snr[i], sir[i], c, [p[i] for p in pt] if rob else None, **o))
    return [np.concatenate(v) for v in zip(*R)]

