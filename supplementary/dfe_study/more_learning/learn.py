"""Shared code of this study; channels, coding and decoder come from ../width_check/common.py and WORKDIR (a built copy of ../transfer200)."""
import sys, subprocess
from pathlib import Path
ME = Path(__file__).resolve().parent; sys.path.insert(0, str(ME.parent / 'width_check'))
from common import *
so2 = ME / f'learn_{os.getpid()}.so' if __name__ != '__main__' else ME / 'learn.so'
subprocess.run(f'g++ -O3 -ffast-math -march=native -fPIC -shared {ME}/learn.cpp -o {so2}'.split(), check=True)
lf = c.ct.CDLL(str(so2)).learn; so2.unlink()
lf.argtypes = [c.ct.c_int] * 10 + [c.ct.c_double] * 3 + [N1, N1, c.C] + [N1] * 4 + [c.ct.c_long]; lf.restype = None
OUT = dict(linear=0, tanh=1, logistic=2, dfe=3)
def raw(y, p, D, o):
    """o: dict(out, H, K, R, M, mup, mu, mur)"""
    out = o['out']; H = 1 if out == 'dfe' else o['H']; W, v = (np.zeros(D), np.ones(1)) if out == 'dfe' else start(H, D, 'random')
    d, q, l = (np.empty(len(y)) for _ in range(3))
    lf(len(y), *WIN[D], H, OUT[out], P, o.get('K', 0), o.get('R', 0), o.get('M', 4096), o.get('mup', .1), o['mu'], o.get('mur', o['mu']), W, v, y, p, d, q, l, 7); return d, q, l
def rx2(y, p, D, o):
    d, q, l = raw(y, p, D, o); dis = int((d[SL] != np.where(l[SL] >= 0, 1, -1)).sum()); q[P - 1] = p[P - 1]
    return c.decode_data((q[SL] * q[P - 1:SL.stop - 1]).reshape(F, -1)[:, c.inv], 'soft'), dis, d
def hall2(job):
    b, hz, os_ = job; info, p, y = hall(b, 120, 60, hz); x = np.random.default_rng([732414, b]).choice([-1., 1.], 20000); t = c.source(info, x[:P], x[P + 404 * F:]); r = []
    for o in os_: u, dis, d = rx2(y, p, 22, o); r.append([(u != info).any(1).sum(), dis, (d[SL] != t[SL]).sum()])
    return r
def echo2(job):
    b, snr, os_ = job; x, H, N = c.inputs('Echo64', 10, 70, b); a = 10 ** (-snr / 20); info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200)); r = []
    t = c.source(info, x[:P], x[P + 404 * F:]); p = np.r_[t[:P], np.zeros(len(t) - P)]; y = c.forward(t, H[0], N[0] * a)   # first hop only
    for o in os_: u, dis, d = rx2(y, p, 358, o); r.append([(u != info).any(1).sum(), dis, (d[SL] != t[SL]).sum()])
    return r
