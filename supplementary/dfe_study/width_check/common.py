"""Shared code. The simulation modules come from a built copy of transfer200 (WORKDIR, `bash reproduce.sh build`)."""
import os, subprocess, sys
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'): os.environ[k] = '1'
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
work = Path(sys.argv[1]).resolve(); os.chdir(work); sys.path.insert(0, str(work))
from factory_link import pair, c
P, F, SL = 4096, 38, slice(4096, 4096 + 404 * 38)
MUS = (.0125, .025, .05, .1, .2)
WIN = {22: (8, 1, 6), 46: (17, 4, 12), 358: (129, 16, 100)}
so = HERE / 'probe.so'
subprocess.run(f'g++ -O3 -ffast-math -march=native -fPIC -shared {HERE}/probe.cpp -o {so}'.split(), check=True)
fn = c.ct.CDLL(str(so)).probe
N1 = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
fn.argtypes = [c.ct.c_int] * 6 + [c.ct.c_double, N1, N1, c.C] + [N1] * 4; fn.restype = None

def start(H, D, how):
    if how == 'archive':
        return .01 * np.sin(np.outer(np.arange(1, H + 1), np.arange(1, D + 1)) * 1.61803398875).ravel(), np.full(H, 1 / H)
    g = np.random.default_rng([20261226, H, D])
    return g.uniform(-1, 1, H * D) / np.sqrt(D), g.uniform(-1, 1, H) / np.sqrt(H)

def rx(y, p, D, kind, H, how, mu):
    """Decoded bits, disagreements with the linear rule on payload symbols."""
    act = dict(tanh=1, twin=0, dfe=2)[kind]
    W, v = (np.zeros(D), np.ones(1)) if act == 2 else start(H, D, how)
    d, q, l = (np.empty(len(y)) for _ in range(3))
    fn(len(y), *WIN[D], H, act, mu, W, v, y, p, d, q, l)
    dis = int((d[SL] != np.where(l[SL] >= 0, 1, -1)).sum()); q[P - 1] = p[P - 1]
    z = (q[SL] * q[P - 1:SL.stop - 1]).reshape(F, -1)[:, c.inv]
    return c.decode_data(z, 'soft'), dis

def hall(b, L, B, hz):
    g = np.random.default_rng([732414, b]); x = g.choice([-1., 1.], 20000)
    noise = (g.normal(size=20000) + 1j * g.normal(size=20000)) / np.sqrt(2)
    info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200))
    t = c.source(info, x[:P], x[P + 404 * F:]); p = np.r_[t[:P], np.zeros(len(t) - P)]
    return info, p, c.forward(t, pair(b, L, B, hz)[0], noise * 10 ** (-14 / 20))

def hall_trial(job):
    b, L, B, hz, rxs = job; info, p, y = hall(b, L, B, hz); out = []
    for r in rxs:
        o, dis = rx(y, p, *r); out.append(np.r_[(o != info).sum(1), dis])
    return np.array(out)

def echo_trial(job):
    b, snr, rxs = job; x, H, N = c.inputs('Echo64', 10, 70, b); a = 10 ** (-snr / 20)
    info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200)); out = []
    for r in rxs:
        bits, dis = info, []
        for h, n in zip(H, N):
            t = c.source(bits, x[:P], x[P + 404 * F:]); p = np.r_[t[:P], np.zeros(len(t) - P)]
            bits, e = rx(c.forward(t, h, n * a), p, *r); dis.append(e)
        out.append([(bits != info).sum(), *dis])
    return np.array(out)

def boot(x, seed):
    n = len(x); w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), 10000)
    return np.quantile(w @ x / n, [.025, .975])

def run(f, jobs):
    with Pool(4) as pool: return np.array(pool.map(f, jobs, chunksize=2))
