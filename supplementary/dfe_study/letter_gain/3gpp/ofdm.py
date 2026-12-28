"""One resource block of an OFDM downlink (NB-IoT or RedCap), one receive antenna, one unknown co-channel interferer: is a cheap classical joint receiver already close to the best possible one?
y = h x + g b + w on 12 subcarriers x 14 symbols, QPSK, 16 known reference elements of the wanted cell; h and g constant over the block (0.4 dB variation measured in 180 kHz, bandwidth.csv), interferer data and references unknown.
Receivers: ignore the interferer; joint detection with g estimated from EST blind elements (two starts, five EM steps); joint detection told h and g. -> ofdm.csv, with real multiplications per element."""
import numpy as np, pandas as pd
from pathlib import Path
Q = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / 2 ** .5; g = np.random.default_rng(5); N = 168; P = 16; B = 4000; rows = []
cn = lambda *s: (g.normal(size=s) + 1j * g.normal(size=s)) / 2 ** .5
for sir in (4, 8, 12):
    x, b = g.integers(0, 4, (2, B, N)); h = np.exp(2j * np.pi * g.random((B, 1))); q = 10 ** (-sir / 20) * np.exp(2j * np.pi * g.random((B, 1))); y = h * Q[x] + q * Q[b] + .1 * cn(B, N); hd = (y[:, :P] * Q[x[:, :P]].conj()).mean(1, keepdims=True)
    def joint(H, G): d = abs(y[:, :, None] - (H[..., None, None] * Q[:, None] + G[..., None, None] * Q).reshape(B, 1, 16)) ** 2; return d
    bits = lambda a: np.stack([a < 2, a % 2 == 0], -1); res = lambda n, a, m: rows.append(dict(sir=sir, receiver=n, ber=(bits(a[:, P:]) != bits(x[:, P:])).mean(), blocks0=(a[:, P:] == x[:, P:]).all(1).mean(), mults=m))
    one = lambda H: (abs(y[:, :, None] - H[..., None] * Q) ** 2).argmin(2); res('ignore interferer', one(hd), 4)
    for est in (24, 48, 96):
        best = None; r0 = np.sqrt(np.maximum((abs(y - hd * Q[one(hd)]) ** 2).mean(1, keepdims=True) - .01, .02))
        for st in (0, 1):
            H, G = hd.copy(), r0 * np.exp(1j * (np.angle(hd) + np.pi / 4 * st + .2)); v = .1
            for it in range(5):
                yy = y[:, :est, None]; m = (H[..., None] * Q[:, None] + G[..., None] * Q).reshape(B, 1, 16) if False else (H[:, :, None] * Q[None, :, None] + G[:, :, None] * Q[None, None, :]).reshape(B, 1, 16)
                d = abs(yy - m) ** 2; ix = np.arange(P); w = np.exp(-(d - d.min(2, keepdims=True)) / v); K = np.repeat(np.arange(4), 4); w[:, :P] *= (K[None, None] == x[:, :P, None]); w /= w.sum(2, keepdims=True) + 1e-30; v = max(.02, v * .5)
                X, Z = np.repeat(Q, 4), np.tile(Q, 4); ex, eb, c = w @ X, w @ Z, (w @ (X.conj() * Z)).sum(1); ys = y[:, :est]; a1, a2 = (ys * ex.conj()).sum(1), (ys * eb.conj()).sum(1); D = est * est - abs(c) ** 2; H, G = ((est * a1 - c * a2) / D)[:, None], ((est * a2 - c.conj() * a1) / D)[:, None]
            m = (H[:, :, None] * Q[None, :, None] + G[:, :, None] * Q[None, None, :]).reshape(B, 1, 16); D = abs(y[:, :, None] - m) ** 2; cst = D[:, :est].min(2).sum(1); a = D.argmin(2) // 4
            best = (cst, a) if best is None else (np.minimum(cst, best[0]), np.where((cst < best[0])[:, None], a, best[1]))
        res(f'joint, {est} elements', best[1], round(32 + 2 * 5 * est * (32 + 16 + 12) / N))
    m = (h[:, :, None] * Q[None, :, None] + q[:, :, None] * Q[None, None, :]).reshape(B, 1, 16); res('joint, told h and g', (abs(y[:, :, None] - m) ** 2).argmin(2) // 4, 32)
d = pd.DataFrame(rows); d.to_csv(Path(__file__).parent / 'ofdm.csv', index=False, float_format='%.5g'); print(d.to_string())
