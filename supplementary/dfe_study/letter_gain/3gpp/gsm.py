"""EC-GSM-IoT bursts with one unknown co-channel burst, one receive antenna. GMSK (BT 0.3, exact phase), 148 symbols with a 26-symbol training sequence in the middle, typical-urban channel (3GPP TS 45.005, 6 taps) for both signals,
static within a burst, network synchronised to within one symbol, receive filter of 240 kHz (root raised cosine shape, roll-off 0.3), one sample per symbol, derotated: y_n = sum h_k s_(n-k) + sum g_k b_(n-k) + w_n with real s, b = +-1."""
import math, numpy as np, torch
TSC = torch.tensor([[1 - 2. * int(c) for c in t] for t in ('00100101110000100010010111', '00101101110111100010110111', '01000011101110100100001110', '01000111101101000100011110', '00011010111001000001101011', '01001110101100000100111010', '10100111110110001010011111', '11101111000100101110111100')])
N, OS, FS = 148, 4, 4 * 1625e3 / 6; MID = slice(61, 87); DATA = torch.tensor([*range(3, 60), *range(88, 145)]); PAD = 16; LEN = (N + 2 * PAD) * OS
TU = (np.array([0, .2, .5, 1.6, 2.3, 5.]) * 1e-6, 10 ** (np.array([-3, 0, -2, -6, -8, -10.]) / 10))
def pulse():                                              # frequency pulse of GMSK, 5 symbols long, sum 1/2
    t = (np.arange(5 * OS) + .5) / OS - 2.5; a = 2 * math.pi * .3 / math.log(2) ** .5; q = np.vectorize(lambda x: .5 * math.erfc(x / 2 ** .5)); g = q(a * (t - .5)) - q(a * (t + .5)); return torch.tensor(g / g.sum() / 2, dtype=torch.float64)
GP = pulse(); F = torch.fft.fftfreq(LEN, 1 / FS, dtype=torch.float64)
def rrc(f, B=240e3, r=.3): a = f.abs() / (B / 2); return torch.where(a <= 1 - r, 1., torch.where(a >= 1 + r, 0., torch.cos(math.pi / 4 * (a - 1 + r) / r)))
RX = rrc(F); RX = RX / (RX ** 2).mean().sqrt()             # unit noise power after the filter
def modulate(s):
    """s: (n, N) of +-1, the data after derotation; differential precoding as in the standard, extended by ones"""
    n = len(s); d = torch.cat([torch.ones(n, PAD), s, torch.ones(n, PAD)], 1).double(); a = d * torch.cat([torch.ones(n, 1), d[:, :-1]], 1); u = torch.zeros(n, LEN, dtype=torch.float64); u[:, ::OS] = a
    ph = math.pi * torch.nn.functional.conv1d(u[:, None], GP.flip(0)[None, None], padding=len(GP) - 1)[:, 0, :LEN].cumsum(1); return torch.polar(torch.ones_like(ph), ph)
def fade(n, g, late):
    p = torch.tensor(TU[1] / TU[1].sum()); c = torch.complex(torch.randn(n, 6, generator=g, dtype=torch.float64), torch.randn(n, 6, generator=g, dtype=torch.float64)) * (p / 2).sqrt(); return (c[:, :, None] * torch.exp(-2j * math.pi * F * (torch.tensor(TU[0])[None, :, None] + late[:, None, None]))).sum(1)
ROT = torch.polar(torch.ones(N + 8, dtype=torch.float64), -math.pi / 2 * torch.arange(N + 8, dtype=torch.float64))
def bursts(n, snr, sir, g):
    """-> own symbols, own code, interferer symbols, its code, y (n, N + 4) complex: y[:, i] depends on s[:, i - 4 .. i]. Mean powers set SNR (in the receive filter) and SIR; fading is not normalised"""
    t = lambda x: torch.as_tensor(x, dtype=torch.float64).reshape(-1, 1); own = torch.randint(0, 8, (n,), generator=g); oth = (own + torch.randint(1, 8, (n,), generator=g)) % 8; r = []
    for c in (own, oth): s = 2. * torch.randint(0, 2, (n, N), generator=g) - 1; s[:, :3] = 1; s[:, -3:] = 1; s[:, MID] = TSC[c]; r.append(s)
    T = 6 / 1625e3; late = torch.rand(n, generator=g, dtype=torch.float64) * T; x = torch.fft.fft(modulate(r[0])) * fade(n, g, torch.zeros(n, dtype=torch.float64)) + 10 ** (-t(sir) / 20) * torch.fft.fft(modulate(r[1])) * fade(n, g, late)
    w = torch.complex(torch.randn(n, LEN, generator=g, dtype=torch.float64), torch.randn(n, LEN, generator=g, dtype=torch.float64)) * 10 ** (-t(snr) / 20) / 2 ** .5; G = RX / (RX.max()); y = torch.fft.ifft(x * G) + torch.fft.ifft(torch.fft.fft(w) * RX)
    return r[0], own, r[1], oth, (y[:, PAD * OS + OFF::OS][:, :N + 4] * ROT[:N + 4]).to(torch.complex64)
OFF = 8
def cols(s, a, b, L): return torch.stack([s[..., a - k:b - k] for k in range(L)], -1)   # rows n = a..b-1 of s_(n-k)
if __name__ == '__main__':
    g = torch.Generator().manual_seed(1)
    for OFF in range(0, 13, 2):                           # sampling instant: how much of a clean burst do 5 or 4 or 3 taps explain?
        s, _, _, _, y = bursts(400, 60, 60, g); e = []
        for L in (3, 4, 5, 6): X = cols(s, 8, 145, L).to(torch.complex64); h = torch.linalg.lstsq(X, y[:, 8:145, None]).solution; e.append((((y[:, 8:145, None] - X @ h).abs() ** 2).sum() / (y[:, 8:145].abs() ** 2).sum()).item())
        print(OFF, 'residual for 3, 4, 5, 6 taps (dB)', [round(10 * math.log10(x), 1) for x in e], 'mean power %.2f' % (y[:, 8:145].abs() ** 2).mean())
