"""Whole-frame recurrent receiver in PyTorch (CUDA if present). See PROTOCOL.md, part "Improved network".
python gru.py train [hidden] [steps] [batch] [seed]  -> gru/h{hidden}_s{seed}.pt
python gru.py speed                                  -> frames per second of simulation, training and detection"""
import sys, time, math
from pathlib import Path
import torch
from torch import nn
HERE = Path(__file__).resolve().parent; OUT = HERE / 'gru'; DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
K, M, T = 13, 64, 82                                   # known symbols, payload, frame with 5 tail samples
def taps(n, g):
    u = lambda a, b: a + (b - a) * torch.rand(n, 1, device=DEV, generator=g); h = torch.cat([torch.ones(n, 1, device=DEV), u(.3, .7), u(.2, .5)], 1); return h / h.norm(dim=1, keepdim=True)
def fir(s, h): return h[:, :1] * s + h[:, 1:2] * nn.functional.pad(s, (1, 0))[:, :-1] + h[:, 2:] * nn.functional.pad(s, (2, 0))[:, :-2]
def simulate(n, snr, sir, g):
    """n frames of the channel of explore3.link; snr and sir are tensors (n,1). Returns symbols and rotated samples (n,T,2)."""
    bits = lambda: 2. * torch.randint(0, 2, (n, T), device=DEV, generator=g) - 1; ph = lambda: 2 * math.pi * torch.rand(n, 1, device=DEV, generator=g); nz = lambda: torch.randn(n, T, device=DEV, generator=g)
    s = bits(); u = fir(s, taps(n, g)); y = torch.polar(torch.ones(n, 1, device=DEV), ph()) * (u / torch.sqrt(1 + (u / 1.2) ** 2)) + (.5 * 10 ** (-snr / 10)).sqrt() * torch.complex(nz(), nz())
    y = y + 10 ** (-sir / 20) * torch.polar(torch.ones(n, 1, device=DEV), ph()) * fir(bits(), taps(n, g)); return s, rotate(y, s)
def rotate(y, s):
    z = y * torch.polar(torch.ones(len(y), 1, device=y.device), -.5 * torch.angle((y ** 2).sum(1, keepdim=True))); z = torch.stack([z.real, z.imag], 2); c = (z[:, :K, 0] * s[:, :K]).sum(1); return z * torch.where(c >= 0, 1., -1.)[:, None, None]
class Net(nn.Module):
    def __init__(self, h): super().__init__(); self.h = h; self.rnn = nn.GRU(3, h, batch_first=True, bidirectional=True); self.out = nn.Linear(2 * h, 1)
    def forward(self, z, s): k = s.clone(); k[:, K:] = 0; return self.out(self.rnn(torch.cat([z, k[:, :, None]], 2))[0])[:, :, 0]
def cost(h): return 2 * (3 * h * (h + 3) + 3 * h) + 2 * h  # real multiplications per received symbol, without activations
def errors(net, z, s):
    """bit errors per frame after differential decoding, as for the other receivers"""
    with torch.no_grad(): t = torch.where(net(z, s) >= 0, 1., -1.); t[:, :K] = s[:, :K]; return (t[:, K:K + M] * t[:, K - 1:K + M - 1] != s[:, K:K + M] * s[:, K - 1:K + M - 1]).sum(1)
def draw(n, g):
    """training frames: SNR 14 to 26 dB for 70%, 0 to 26 dB for the rest; SIR 2 to 12 dB for half, 2 to 22 dB for the rest"""
    u = lambda a, b: a + (b - a) * torch.rand(n, 1, device=DEV, generator=g); c = lambda p: torch.rand(n, 1, device=DEV, generator=g) < p
    return simulate(n, torch.where(c(.7), u(14, 26), u(0, 26)), torch.where(c(.5), u(2, 12), u(2, 22)), g)
def train(h=32, steps=30000, batch=512, seed=0, log=print):
    """Bit loss first; the last 40% of the steps use the soft packet error 1 - P(all bits right)."""
    torch.manual_seed(seed); g = torch.Generator(DEV).manual_seed(99000000 + seed); net = Net(h).to(DEV); opt = torch.optim.Adam(net.parameters(), 3e-3); t0 = time.time(); gv = torch.Generator(DEV).manual_seed(98500000)
    val = {r: simulate(4000, torch.full((4000, 1), 20., device=DEV), torch.full((4000, 1), float(r), device=DEV), gv) for r in (4, 8, 12)}
    for i in range(1, steps + 1):
        for q in opt.param_groups: q['lr'] = 3e-3 * min(1, i / 500) * .5 * (1 + math.cos(math.pi * i / steps)) + 1e-5
        s, z = draw(batch, g); l = nn.functional.softplus(-net(z, s)[:, K:K + M] * s[:, K:K + M]).sum(1); loss = l.mean() / M if i <= .6 * steps else (1 - torch.exp(-l)).mean() + .2 * l.mean() / M
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if i % max(1, steps // 10) == 0: log(i, round(time.time() - t0), *[f'SIR {r}: BER {e.float().mean() / M:.4f} packets {(e == 0).float().mean():.3f}/{(e <= 3).float().mean():.3f}' for r, e in ((r, errors(net, v[1], v[0])) for r, v in val.items())], flush=True)
    OUT.mkdir(exist_ok=True); torch.save({k: v.cpu() for k, v in net.state_dict().items()}, OUT / f'h{h}_s{seed}.pt'); return net
def load(f): d = torch.load(f, map_location=DEV, weights_only=True); n = Net(d['out.weight'].shape[1] // 2).to(DEV); n.load_state_dict(d); return n.eval()
if __name__ == '__main__':
    print('device', DEV, torch.cuda.get_device_name() if DEV == 'cuda' else '')
    if sys.argv[1] == 'train': a = [int(x) for x in sys.argv[2:]]; print('multiplications per symbol', cost(a[0] if a else 32)); train(*a)
    else:
        g = torch.Generator(DEV).manual_seed(1); net = Net(32).to(DEV); n = 512; sync = torch.cuda.synchronize if DEV == 'cuda' else (lambda: None)
        def clock(f, k=30): f(); sync(); t = time.time(); [f() for _ in range(k)]; sync(); return round(k * n / (time.time() - t))
        print('simulate', clock(lambda: draw(n, g))); s, z = draw(n, g); print('detect', clock(lambda: errors(net, z, s))); print('train', clock(lambda: net(z, s).square().mean().backward()))
