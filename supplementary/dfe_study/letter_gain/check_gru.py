"""PyTorch port against the NumPy/C++ pipeline: same rotation on the same samples, and the same BER of the archived frozen network on frames of both simulators."""
import sys; sys.argv[1:] = ['dev']
import torch, gru
from explore6 import *
f = np.load(HERE / 'mc/fit.npz'); W, v = f['W0'].copy(), f['v0'].copy()
def ber(s, z): t = s.copy(); t[13:] = 1; L.dfe2(82, 13, 2, 32, P(W), P(v), P(z), P(t)); return np.mean(t[13:77] * t[12:76] != s[13:77] * s[12:76])
g = np.random.default_rng(5); d = 0; A = []; n = 20000
for i in range(n):
    s, y, _ = link(g, 300, 20, 8, 1); s, y = s[:82], y[:82]; z = rot(y); z = np.ascontiguousarray(z if z[:13, 0] @ s[:13] >= 0 else -z); A.append(ber(s, z))
    if i < 200: d = max(d, abs(gru.rotate(torch.tensor(y.astype(np.complex64))[None], torch.tensor(s.astype(np.float32))[None])[0].numpy() - z).max())
print('largest difference after rotation', d); g = torch.Generator(gru.DEV).manual_seed(6); o = lambda x: torch.full((n, 1), float(x), device=gru.DEV)
s, z = gru.simulate(n, o(20), o(8), g); s, z = s.cpu().double().numpy(), z.cpu().double().numpy(); B = [ber(s[i].copy(), z[i].copy()) for i in range(n)]
print(f'archived network, BER on NumPy frames {np.mean(A):.5f}, on PyTorch frames {np.mean(B):.5f}, standard error of the difference {np.hypot(np.std(A), np.std(B)) / n ** .5:.5f}')
