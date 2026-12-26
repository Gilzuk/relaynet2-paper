"""gru.py trained on a wide range of channels instead of one; see PROTOCOL.md, part "Wide training". Usage: python gru_wide.py [hidden] [steps] [batch] [seed] -> gru_wide/h{hidden}_s{seed}.pt"""
import sys
import gru
from gru import *
GRID = torch.linspace(math.log(.5), math.log(4.), 40, device=DEV); NONE = 1e6
def rapp(u, A): return u / torch.sqrt(1 + (u / A) ** 2)
def level():
    """output level for each saturation level relative to A = 1.2, as in fair_more.py; last entry: no saturation"""
    g = torch.Generator(DEV).manual_seed(5); u = fir(2. * torch.randint(0, 2, (20000, T), device=DEV, generator=g) - 1, taps(20000, g)); p = lambda A: rapp(u, A).square().mean().sqrt(); return torch.stack([p(1.2) / p(a) for a in [*GRID.exp().tolist(), NONE]])
LEVEL = level()
def wtaps(n, g):
    r = lambda b: b * torch.rand(n, 1, device=DEV, generator=g); h = torch.cat([torch.ones(n, 1, device=DEV), r(1.), r(.9)], 1); return h / h.norm(dim=1, keepdim=True)
def draw(n, g):
    """A log-uniform from 0.5 to 4 (one frame in eight without saturation), second tap U(0, 1), third U(0, .9), one or two interferers; SNR and SIR as in gru.draw"""
    u = lambda a, b: a + (b - a) * torch.rand(n, 1, device=DEV, generator=g); c = lambda p: torch.rand(n, 1, device=DEV, generator=g) < p; bits = lambda: 2. * torch.randint(0, 2, (n, T), device=DEV, generator=g) - 1; ph = lambda: torch.polar(torch.ones(n, 1, device=DEV), u(0, 2 * math.pi)); nz = lambda: torch.randn(n, T, device=DEV, generator=g)
    snr = torch.where(c(.7), u(14, 26), u(0, 26)); sir = torch.where(c(.5), u(2, 12), u(2, 22)); x = u(0, len(GRID) - 1.001); i = x.long(); f = x - i; none = c(.125); A = torch.where(none, NONE, (GRID[i] * (1 - f) + GRID[i + 1] * f).exp()); lv = torch.where(none, LEVEL[-1], LEVEL[i] * (1 - f) + LEVEL[i + 1] * f)
    s = bits(); y = lv * rapp(fir(s, wtaps(n, g)), A) * ph() + (.5 * 10 ** (-snr / 10)).sqrt() * torch.complex(nz(), nz()); two = c(.25); a = 10 ** (-sir / 20)
    y = y + torch.where(two, a / 2 ** .5, a) * ph() * fir(bits(), wtaps(n, g)) + torch.where(two, a / 2 ** .5, 0.) * ph() * fir(bits(), wtaps(n, g)); return s, rotate(y, s)
if __name__ == '__main__':
    gru.draw = draw; gru.OUT = HERE / 'gru_wide'; a = [int(x) for x in sys.argv[1:]]; print('device', DEV, 'levels', [round(LEVEL[j].item(), 3) for j in (0, 17, 39, 40)]); train(*a)
