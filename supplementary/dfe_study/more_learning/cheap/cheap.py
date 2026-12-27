"""Cheaper second looks. Costs are main products per payload symbol: filter D, energy and update 2D when updated."""
import sys; from pathlib import Path; CH = Path(__file__).resolve().parent; sys.path.insert(0, str(CH.parent))
from stage2 import *
_s = CH / f'cheap_{os.getpid()}.so'; subprocess.run(f'g++ -O3 -ffast-math -march=native -fPIC -shared {CH}/cheap.cpp -o {_s}'.split(), check=True); cl = c.ct.CDLL(str(_s)); _s.unlink()
cl.corr.argtypes = [c.ct.c_int] * 6 + [c.ct.c_double] * 2 + [N1] * 4; cl.full.argtypes = [c.ct.c_int] * 6 + [c.ct.c_double, c.C] + [N1] * 3; cl.corr.restype = cl.full.restype = None
MU[40] = .1
def soft(q, p): e = np.convolve((np.sign(q) - q) ** 2, np.ones(256) / 256)[:len(q)] + 1e-3; return np.where(p != 0, p, np.tanh(q / e))
def corr(q, p, u, A, Fp, G, U=1, mup=.1, mu=.02): o = np.empty(len(q)); cl.corr(len(q), P, A, Fp, G, U, mup, mu, q, p, u, o); return o
def full(y, p, u, D, G, U, mu): o = np.empty(len(y)); S_, B, F_ = WIN[D]; cl.full(len(y), S_, B, F_, G, U, mu, y, p, u, o); return o
def mn(q, p): q = q.copy(); q[P - 1] = p[P - 1]; a, b = q[SL], q[P - 1:SL.stop - 1]; return np.sign(a * b) * np.minimum(abs(a), abs(b))
I_ = c.ct.c_int; cl.first.argtypes = [I_] * 6 + [c.ct.c_double, c.C] + [N1] * 3; cl.relook.argtypes = [I_] * 5 + [c.ct.c_double, I_, I_, N1, c.C] + [N1] * 3; cl.first.restype = cl.relook.restype = None
def first(y, p, D, mu): q = np.empty(len(y)); s = np.empty((F + 1) * D); S_, B, F_ = WIN[D]; cl.first(len(y), S_, B, F_, P, F, mu, y, p, q, s); return q, s.reshape(F + 1, D)
def relook(y, p, u, D, mu, G, f, w0, q):
    """second look at frame f with one frame of warm-up from the stored weights; q holds the scores used outside"""
    o = q.copy(); t0 = P + 404 * (f - 1); S_, B, F_ = WIN[D]; cl.relook(len(y), S_, B, F_, G, mu, t0, t0 + 808, w0.copy(), y, p, u, o); return o
def dec1(z): return c.decode_data(np.ascontiguousarray(np.asarray(z, float).reshape(-1, 404)[:, c.inv]), 'soft') if len(np.ravel(z)) == 404 * F else None
def doubt(z, bits):
    """share of the total score that contradicts the re-encoded decoded frame, per frame"""
    zz = np.asarray(z).reshape(F, 404)[:, c.inv]; x = c.enc(bits); return (abs(zz) * (np.sign(zz) != x)).sum(1) / abs(zz).sum(1)
