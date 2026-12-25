"""Shared code. WORKDIR is a built copy of ../transfer200 holding small_13_{1,2,4,8}.npz."""
import os, subprocess, sys, ctypes as ct
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'): os.environ[k] = '1'
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
os.chdir(Path(sys.argv[1]).resolve()); sys.path.insert(0, os.getcwd())
from small_train import channel
subprocess.run(f'g++ -O3 -march=native -ffast-math -shared -fPIC {HERE}/kernel.cpp -o {HERE}/kernel.so'.split(), check=True)
fn = ct.CDLL(str(HERE / 'kernel.so')).run; fn.restype = None
ptr = lambda a: None if a is None else a.ctypes.data_as(ct.c_void_p)
fn.argtypes = [ct.c_int] * 6 + [ct.c_double] * 2 + [ct.c_void_p] * 7 + [ct.c_int]
def weights(H):
    f = np.load('fits.npz')
    w = np.c_[f['U'].reshape(200, -1), f['V'].reshape(200, -1)] if H == 12 else np.load(f'small_13_{H}.npz')['weights']
    w = w.astype(float); return w[:, :13 * H].reshape(200, 13, H).transpose(0, 2, 1).copy(), w[:, 13 * H:].copy()
LS = np.load('fits.npz')['ls'].astype(float)
def block(seed, snr):
    _, s, y, _ = channel(np.random.default_rng(seed), 20000, snr)
    return s, np.ascontiguousarray((y * np.exp(-.5j * np.angle(np.sum(y[:20] ** 2)))).real)
def go(s, z, W, v, act=1, P=0, start=205, cal=0, m0=0., m1=0., B=None, ns=0):
    out = np.zeros(5, np.int64); save = np.zeros((ns, 14)) if ns else None
    W = np.ascontiguousarray(W, float); v = np.ascontiguousarray(v, float)
    fn(len(z), P, start, len(v), act, cal, m0, m1, ptr(W), ptr(v), ptr(B), ptr(z), ptr(s), ptr(out), ptr(save), ns)
    return (out, save) if ns else out
one = np.ones(1)
