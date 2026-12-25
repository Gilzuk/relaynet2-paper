"""Part C of PROTOCOL.md. Usage: python diversity.py WORKDIR -> diversity.csv"""
import os, sys, subprocess
from pathlib import Path
HERE = Path(__file__).resolve().parent; work = Path(sys.argv[1]).resolve(); os.chdir(work); sys.path.insert(0, str(work))
import small_train as st
from small_train import *
import ctypes as ct, pandas as pd
RUNS = range(4101, 4141); K = len(RUNS)
def fit(job):
    seed, per = job
    if per == 4:
        f = np.load('fits.npz'); i = seed - 4101; return f['ls'][i], np.r_[f['U'][i].ravel(), f['V'][i].ravel()]
    src = Path('small_train.py').read_text(); a = 'range(4)'; b = 'total//4+int(j<total%4)'   # 4 blocks per SNR -> per
    assert src.count(a) == src.count(b) == 1
    ns = {'__name__': 'x'}; exec(src.replace(a, f'range({per})').replace(b, f'total//{per}+int(j<total%{per})'), ns)
    return ns['train']((seed, 12, 13))
def score(W, H, x, noise, z):
    w = np.ascontiguousarray(W.reshape(K // 8, 8, -1).transpose(0, 2, 1), float); out = np.zeros((K, 2), np.int32); fun(13, H, x, noise, z, w, out); return out
def test(b):
    g = np.random.default_rng(25100000 + b); n = 10; x, _, y, _ = channel(g, 20000, n)
    noise = g.normal(0, np.sqrt(.5 * 10 ** (-n / 10)), len(x)) / np.sqrt(g.exponential(1., len(x)))
    z = np.ascontiguousarray((y * np.exp(-.5j * np.angle(np.sum(y[:20] ** 2)))).real)
    return [[score(np.c_[l, np.ones(K)], 1, x, noise, z), score(w, 12, x, noise, z)] for l, w in fits]
if __name__ == '__main__':
    src = Path('small.cpp').read_text(); assert src.count('j<25') == 1; Path('small40.cpp').write_text(src.replace('j<25', 'j<5'))
    subprocess.run('g++ -O3 -march=native -ffast-math -shared -fPIC small40.cpp -o small40.so -lmvec'.split(), check=True)
    fun = ct.CDLL('./small40.so').evaluate; fun.restype = None
    fun.argtypes = [ct.c_int] * 2 + [np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')] * 4 + [np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')]
    pers = (4, 16, 64)
    with Pool(4) as p: r = p.map(fit, [(s, q) for q in pers for s in RUNS], chunksize=1)
    fits = [(np.array([a for a, _ in r[i * K:(i + 1) * K]]), np.array([b for _, b in r[i * K:(i + 1) * K]])) for i in range(3)]
    with Pool(4) as p: e = np.array(p.map(test, range(200)), float)   # block, condition, receiver, run, node
    from archive import read
    old = read(10)[0][:K]                                             # run, block, (ls_relay, ls_dest, net_relay, net_dest)
    assert np.array_equal(e[:, 0, 0].transpose(1, 0, 2), old[:, :, :2]) and np.array_equal(e[:, 0, 1].transpose(1, 0, 2), old[:, :, 2:]), 'archive'
    e /= 19790; g = np.random.default_rng(3); wb = g.multinomial(200, np.full(200, 1 / 200), 10000) / 200; wr = g.multinomial(K, np.full(K, 1 / K), 10000) / K; rows = []
    for i, q in enumerate(pers):
        d = e[:, i, 1, :, 1] - e[:, i, 0, :, 1]; lo, hi = np.quantile(((wb @ d) * wr).sum(1), [.025, .975]); m = e[:, i].mean((0, 2))
        rows.append(dict(training_blocks=3 * q, runs=K, ls_relay=m[0, 0], learned_relay=m[1, 0], ls_dest=m[0, 1], learned_dest=m[1, 1], diff_dest=d.mean(), lo=lo, hi=hi, wins=int((d.mean(0) < 0).sum()))); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(HERE / 'diversity.csv', index=False, float_format='%.6g')
