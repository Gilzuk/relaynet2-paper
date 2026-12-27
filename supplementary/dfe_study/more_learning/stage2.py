"""Classifier behind the linear DFE: for every coded bit x_t = s_t s_{t-1} a logit from the scores around it, trained offline on many channels.
Exploration on development trials. python stage2.py WORKDIR data|fit"""
from learn import *
MU = {5: .025, 20: .05, 70: .1, 'echo': .2}; L = 4
def feats(q, d, y):
    """q[t-L-1..t+L], short and long averages of the squared error, all scaled by the long average of |q|; arrays over the payload"""
    e = (d - q) ** 2; cs = lambda a, w: (lambda k: (k[w:] - k[:-w]) / w)(np.cumsum(np.r_[np.zeros(w), a, np.zeros(0)])) if w else a
    ma = lambda a, w: np.convolve(a, np.ones(w) / w)[:len(a)]; e16, e256 = ma(e, 16), ma(e, 256); ef = np.r_[e16[8:], np.full(8, e16[-1])]
    qq = np.r_[np.zeros(L + 1), q, np.zeros(L)]; X = np.lib.stride_tricks.sliding_window_view(qq, 2 * L + 2)[SL]
    return np.c_[X, np.log(ef[SL] + 1e-3), np.log(e256[SL] + 1e-3)].astype('f')
def one2(job):
    w, b, snr = job
    if w == 'echo':
        x, H, N = c.inputs('Echo64', 10, 70, b); info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200)); t = c.source(info, x[:P], x[P + 404 * F:]); p = np.r_[t[:P], np.zeros(len(t) - P)]; y = c.forward(t, H[0], N[0] * 10 ** (-snr / 20)); D = 358
    else:
        g = np.random.default_rng([732414, b]); x = g.choice([-1., 1.], 20000); n = (g.normal(size=20000) + 1j * g.normal(size=20000)) / np.sqrt(2)
        info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200)); t = c.source(info, x[:P], x[P + 404 * F:]); p = np.r_[t[:P], np.zeros(len(t) - P)]; y = c.forward(t, pair(b, 120, 60, w)[0], n * 10 ** (-snr / 20)); D = 22
    d, q, l = raw(y, p, D, dict(out='dfe', mu=MU[w])); q[:P] = np.where(p[:P] != 0, p[:P], q[:P]) if False else q[:P]
    return feats(q, d, y), (t[SL] * t[P - 1:SL.stop - 1]).astype('i1'), info.astype('i1'), t[SL].astype('i1')
def decode(z): return c.decode_data(np.asarray(z, float).reshape(F, -1)[:, c.inv], 'soft')
def frames(jobs):
    with Pool(4) as pool: return np.array(pool.map(fe, jobs, chunksize=4))
def fe(a): z, info = a; o = decode(z) != info; return [o.any(1).sum(), o.sum()]
_so = ME / f'second_{os.getpid()}.so'; subprocess.run(f'g++ -O3 -ffast-math -march=native -fPIC -shared {ME}/second.cpp -o {_so}'.split(), check=True); sf = c.ct.CDLL(str(_so)).second; _so.unlink()
sf.argtypes = [c.ct.c_int] * 5 + [c.ct.c_double, c.C] + [N1] * 3; sf.restype = None
def look(y, p, q, D, mu, G, soft):
    """second pass with tentative symbols from q; soft: tanh(q / error variance) instead of the sign"""
    e = np.convolve((np.sign(q) - q) ** 2, np.ones(256) / 256)[:len(q)] + 1e-3; u = np.tanh(q / e) if soft else np.where(q >= 0, 1., -1.); u = np.where(p != 0, p, u); o = np.empty(len(y))
    S_, B, F_ = WIN[D]; sf(len(y), S_, B, F_, G, mu, y, p, u, o); return o
def sim(w, b, snr):
    a = 10 ** (-snr / 20); info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200))
    if w == 'echo': x, H, N = c.inputs('Echo64', 10, 70, b); h, n, D = H[0], N[0], 358
    else: g = np.random.default_rng([732414, b]); x = g.choice([-1., 1.], 20000); n = (g.normal(size=20000) + 1j * g.normal(size=20000)) / np.sqrt(2); h, D = pair(b, 120, 60, w)[0], 22
    t = c.source(info, x[:P], x[P + 404 * F:]); p = np.r_[t[:P], np.zeros(len(t) - P)]; return info, t, p, c.forward(t, h, n * a), D
