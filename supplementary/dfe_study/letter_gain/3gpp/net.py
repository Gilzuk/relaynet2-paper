"""GRU receiver for gsm.py, same form as ../gru.py: python net.py HIDDEN STEPS BATCH SEED. Inputs per symbol: real and imaginary part of the sample two symbols later (centre of the response), rotated by the strongest own tap estimated from the training sequence and scaled to unit power, and the training symbols."""
import sys, time
from classic import *
class Net(torch.nn.Module):
    def __init__(s, H): super().__init__(); s.r = torch.nn.GRU(3, H, batch_first=True, bidirectional=True); s.o = torch.nn.Linear(2 * H, 1)
    def forward(s, x): return s.o(s.r(x)[0])[..., 0]
def feat(y, own):
    h, _ = ls(y[:, 64:87], tscs(own, 64, 87, 4), .1); m = h.gather(1, h.abs().argmax(1, keepdim=True)); z = y[:, 1:N + 1] * m.conj() / m.abs(); z = z / (z.abs() ** 2).mean(1, keepdim=True).sqrt(); k = torch.zeros(len(y), N); k[:, MID] = TSC[own]; return torch.stack([z.real.float(), z.imag.float(), k], -1)
if __name__ == '__main__':
    H, steps, batch, seed = map(int, sys.argv[1:5]); torch.set_num_threads(1); torch.manual_seed(seed); g = torch.Generator().manual_seed(750000000 + seed); n = Net(H); opt = torch.optim.Adam(n.parameters(), 3e-3); t0 = time.time()
    ev = {r: bursts(2000, 20, r, torch.Generator().manual_seed(741000000 + r)) for r in (0, 6, 12)}
    for i in range(1, steps + 1):
        for q in opt.param_groups: q['lr'] = 5e-3 * min(1, i / 100) * .5 * (1 + math.cos(math.pi * i / steps)) + 1e-5
        s, own, _, _, y = bursts(batch, 14 + 12 * torch.rand(batch, generator=g), -2 + 16 * torch.rand(batch, generator=g), g); o = n(feat(y, own)); l = torch.nn.functional.softplus(-o[:, DATA] * s[:, DATA]).mean(); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(), 1.); opt.step()
        if i % (steps // 3) == 0:
            with torch.no_grad(): print(H, i, {r: round(ber(n(feat(e[4], e[1])), e[0]), 4) for r, e in ev.items()}, round(time.time() - t0), 's', flush=True)
