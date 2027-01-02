"""NB-IoT downlink block (NPDSCH) with one unknown co-channel cell, one receive antenna; exploration, see ../SEARCH.md.
One subframe, 12 subcarriers x 14 symbols: 8 known reference elements (NRS, one port), 160 QPSK data elements = 320 bits. 120 data bits + CRC of 24 bits, tail-biting convolutional code (133, 171, 165) and rate matching of 3GPP TS 36.212.
Both links Rayleigh, constant over the block (180 kHz, 1 ms); the other cell sends QPSK everywhere, nothing of it is known. The CRC decides: a wrong block with a passing CRC is counted (none is expected)."""
import sys, math, time, numpy as np, torch
A, KB, NR, NP = 120, 144, 168, 8; Q = torch.tensor([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / 2 ** .5
def crcmat():
    p = 0x1864CFB; r = []
    for i in range(A): v = 1 << (A - 1 - i + 24); [v := v ^ (p << (b - 24)) for b in range(A + 23, 23, -1) if v >> b & 1]; r.append([(v >> (23 - j)) & 1 for j in range(24)])
    return torch.tensor(r)
CR = crcmat(); G3 = (0o133, 0o171, 0o165)
def encode(a):
    c = torch.cat([a, a @ CR % 2], 1); s = torch.stack([torch.roll(c, k, 1) for k in range(7)], -1); return c, torch.stack([(s * torch.tensor([(g >> (6 - k)) & 1 for k in range(7)])).sum(-1) % 2 for g in G3], 1)
def match():
    perm = [1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31, 0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30]; R = -(-KB // 32); d = R * 32 - KB; m = np.concatenate([-np.ones(d, int), np.arange(KB)]).reshape(R, 32)[:, perm].T.ravel(); w = np.concatenate([np.where(m >= 0, m + KB * i, -1) for i in range(3)]); w = w[w >= 0]; return torch.tensor(w[:320])
RM = match(); PB = torch.tensor([[(s >> k) & 1 for k in range(6)] for s in range(64)])
OUT = torch.tensor([[[1. - 2 * (bin((((b << 6) | s)) & int(f'{g:07b}', 2)).count('1') % 2) for g in G3] for b in (0, 1)] for s in range(64)])       # state: bit 5 newest
def viterbi(L, wraps=3):
    """tail-biting, max-log, starting from all states equal and running around the block"""
    n = len(L); x = torch.zeros(n, 3 * KB); x[:, RM] = L; x = x.reshape(n, 3, KB); P = torch.tensor([[((ns & 31) << 1) | l for l in (0, 1)] for ns in range(64)]); nb = torch.arange(64) >> 5; o = OUT[P, nb[:, None]]; M = torch.zeros(n, 64); bk = []
    for t in range(wraps * KB): B = torch.einsum('nc,skc->nsk', x[:, :, t % KB], o); M, k = (M[:, P] + B).max(2); bk.append(k)
    q = M.argmax(1); r = torch.arange(n); bits = torch.zeros(n, KB, dtype=torch.long)
    for t in range(wraps * KB - 1, KB - 1, -1):
        if t < 2 * KB: bits[:, t % KB] = q >> 5
        q = P[q, bk[t][r, q]]
    return bits
def crc_ok(c): return (c[:, :A] @ CR % 2 == c[:, A:]).all(1)
cn = lambda g, *s: torch.complex(torch.randn(*s, generator=g), torch.randn(*s, generator=g)) / 2 ** .5
def blocks(n, snr, sir, g):
    """-> c (n, 144), x index (n, 168; the first 8 elements are known), y; mean SNR and SIR"""
    t = lambda v: torch.as_tensor(v, dtype=torch.float32).reshape(-1, 1); c, d = encode(torch.randint(0, 2, (n, A), generator=g)); e = d.reshape(n, -1)[:, RM].reshape(n, 160, 2); x = torch.cat([torch.randint(0, 4, (n, NP), generator=g), 2 * e[..., 0] + e[..., 1]], 1); b = torch.randint(0, 4, (n, NR), generator=g)
    return c, x, cn(g, n, 1) * Q[x] + 10 ** (-t(sir) / 20) * cn(g, n, 1) * Q[b] + 10 ** (-t(snr) / 20) * cn(g, n, NR), b
def llr(z): return torch.stack([z.real, z.imag], -1).reshape(len(z), -1)
def simple(y, x): h = (y[:, :NP] * Q[x[:, :NP]].conj()).mean(1, keepdim=True); v = ((y[:, :NP] - h * Q[x[:, :NP]]).abs() ** 2).mean(1, keepdim=True) * NP / (NP - 1); return llr(y[:, NP:] * h.conj() / v), h     # 4 multiplications per element
def joint(y, x, n0, est=48, its=6, starts=2, known=None):
    """joint detection, the other cell's factor found by EM on the first est elements from two starting phases (QPSK repeats every 90 degrees)"""
    n = len(y); X, Z = Q.repeat_interleave(4), Q.repeat(4); K = torch.arange(4).repeat_interleave(4); h0 = simple(y, x)[1]; best = None; dist = lambda Y, H, G: (Y[..., None] - (H * X + G * Z)[:, None]).abs() ** 2; pw = (y.abs() ** 2).mean(1, keepdim=True)
    if known is not None: D = dist(y, *known)
    else:
        for st in range(starts):
            H = h0; G = (pw - H.abs() ** 2 - n0).clamp_min(.01 * pw).sqrt() * torch.polar(torch.ones(n, 1), H.angle() + math.pi / 4 * st + .2); v = (4 * n0 + .1 * pw)
            for i in range(its):
                Y = y[:, :est]; d = dist(Y, H, G) / v[..., None]; w = torch.exp(-(d - d.min(2, keepdim=True)[0])); w[:, :NP] = w[:, :NP] * (K == x[:, :NP, None]) + 1e-12 * (K == x[:, :NP, None]); w = w / w.sum(2, keepdim=True); w = w.to(X.dtype)
                ex, eb, c = w @ X, w @ Z, (w @ (X.conj() * Z)).sum(1, keepdim=True); a1, a2 = (Y * ex.conj()).sum(1, keepdim=True), (Y * eb.conj()).sum(1, keepdim=True); q = est * est - c.abs() ** 2 + 1.; H, G = (est * a1 - c * a2) / q, (est * a2 - c.conj() * a1) / q; v = (v / 3).clamp_min(n0)
            D = dist(y, H, G); D[:, :NP] = torch.where(K == x[:, :NP, None], D[:, :NP], torch.tensor(1e9)); s = D[:, :est].min(2)[0].sum(1)
            if best is None: best = (s, D)
            else: k = s < best[0]; best = (torch.where(k, s, best[0]), torch.where(k[:, None, None], D, best[1]))
        D = best[1]
    D = D[:, NP:].reshape(n, 160, 4, 4).min(3)[0] / n0; return torch.stack([torch.minimum(D[..., 2], D[..., 3]) - torch.minimum(D[..., 0], D[..., 1]), torch.minimum(D[..., 1], D[..., 3]) - torch.minimum(D[..., 0], D[..., 2])], -1).reshape(n, -1)
def good(L, c): d = viterbi(L); p = crc_ok(d); r = (d == c).all(1); return r, p
if __name__ == '__main__':
    torch.set_num_threads(1); snr = float(sys.argv[1]); t0 = time.time()
    for sir in (0, 5, 10):
        g = torch.Generator().manual_seed(760000000 + sir); st = g.get_state(); c, x, y, b = blocks(2000, snr, sir, g); n0 = 10 ** (-snr / 10); s, ps = good(simple(y, x)[0], c); j, pj = good(joint(y, x, n0), c)
        h = torch.stack([torch.linalg.lstsq(torch.stack([Q[x[i]], Q[b[i]]], 1), y[i]).solution for i in range(2000)]); t, _ = good(joint(y, x, n0, known=(h[:, :1], h[:, 1:])), c); first = torch.where(ps, s, j)
        print(f'SNR {snr:.0f} SIR {sir}: correct blocks: simple {s.float().mean():.3f} joint {j.float().mean():.3f} told both channels {t.float().mean():.3f} | simple, joint on failure {first.float().mean():.3f}, joint used for {(~ps).float().mean():.3f} | wrong with passing CRC {(ps & ~s).sum()} {(pj & ~j).sum()}', round(time.time() - t0), flush=True)

