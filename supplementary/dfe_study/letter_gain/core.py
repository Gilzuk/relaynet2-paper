"""Shared code for the search in SEARCH.md. Own channel generator, so the archived one stays untouched."""
import os, subprocess, ctypes as ct
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'): os.environ[k] = '1'
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.signal import lfilter
HERE = Path(__file__).resolve().parent
so = HERE / 'gain.so'
if not so.exists() or so.stat().st_mtime < (HERE / 'gain.cpp').stat().st_mtime: subprocess.run(f'g++ -O3 -march=native -ffast-math -fopenmp-simd -shared -fPIC {HERE}/gain.cpp -o {so} -lmvec -lm'.split(), check=True)
L = ct.CDLL(str(so)); V, I, N, R = ct.c_void_p, ct.c_int, ct.c_long, ct.c_double; P = lambda a: None if a is None else a.ctypes.data_as(V)
L.train.argtypes = [N, I, I, V, V, V, I, R, V, V, V, V, V]; L.dfe.argtypes = [N, N, I, I, V, V, V, V]; L.trellis.argtypes = [N, N, I, I, I, V, V, V, R, V, V]
for f in (L.train, L.dfe, L.trellis): f.restype = None
def chan(g, n, snr, taps, sir=None, A=1.2, imp=None):
    """Saturated channel; taps 3 as in the paper, longer: extra taps .25(.7)^(j-3) u, u uniform [.6, 1.4]. sir: co-channel BPSK, own 3 taps and phase."""
    s = g.choice([-1., 1.], n); h = np.r_[1., g.uniform(.3, .7), g.uniform(.2, .5), .25 * .7 ** np.arange(taps - 3) * g.uniform(.6, 1.4, taps - 3)]; h /= np.linalg.norm(h)
    u = lfilter(h, [1.], s); y = u / np.sqrt(1 + (u / A) ** 2) * np.exp(1j * g.uniform(0, 2 * np.pi)) + np.sqrt(.5 * 10 ** (-snr / 10)) * (g.normal(size=n) + 1j * g.normal(size=n))
    if sir is not None:
        q = np.r_[1., g.uniform(.3, .7), g.uniform(.2, .5)]; q /= np.linalg.norm(q); y = y + 10 ** (-sir / 20) * np.exp(1j * g.uniform(0, 2 * np.pi)) * lfilter(q, [1.], g.choice([-1., 1.], n))
    if imp is not None: k = g.random(n) < imp[0]; y = y + k * np.sqrt(.5 * imp[1]) * (g.normal(size=n) + 1j * g.normal(size=n))
    return s, y
def real(y, s=None, p=20):
    z = np.ascontiguousarray((y * np.exp(-.5j * np.angle(np.sum(y[:p] ** 2)))).real); return z if s is None or z @ s >= 0 else -z
def feats(z, s, a, b, F):
    return np.ascontiguousarray(np.c_[np.lib.stride_tricks.sliding_window_view(z, 11)[a - 5:b - 5], np.stack([s[a - 1 - r:b - 1 - r] for r in range(F)], 1)])
def cells(s, a, b, m, T):
    c = sum((s[a - j:b - j] > 0).astype(int) << j for j in range(m + 1)); X = np.zeros((b - a, 2 ** (m + 1) + T)); X[np.arange(b - a), c] = 1
    for r in range(T): X[:, 2 ** (m + 1) + r] = s[a - m - 1 - r:b - m - 1 - r]
    return X
def ridge(X, y, w0, lam): return w0 + np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]) + 1e-9 * np.eye(X.shape[1]), X.T @ (y - X @ w0))
def pretrain(q, D, H, X, Y, rate, passes):
    g = np.random.default_rng(q); W, v = g.uniform(-1, 1, (H, D)) / np.sqrt(D), g.uniform(-1, 1, H) / np.sqrt(H); m, s, T = np.zeros(H * D + H), np.zeros(H * D + H), np.zeros(1)
    for k in range(passes): o = g.permutation(len(Y)); L.train(len(Y), D, H, P(X), P(Y), P(o), 3, rate * (.1 if k >= passes * .7 else 1), P(W), P(v), P(m), P(s), P(T))
    return W, v
def adapt(W, v, X, Y, mu, passes=1):
    W, v = W.copy(), v.copy(); T = np.zeros(1)
    for _ in range(passes): L.train(len(Y), W.shape[1], len(v), P(X), P(Y), None, 1, mu, P(W), P(v), None, None, P(T))
    return W, v
L.joint.argtypes = [N, V, V, V, V, I, V, V]; L.joint.restype = None
def joint(z, mean, q, known, lag): a, b = np.ones(len(z)), np.ones(len(z)); L.joint(len(z), P(np.ascontiguousarray(mean)), P(np.ascontiguousarray(q)), P(z), P(known), lag, P(a), P(b)); return a, b
L.joint2.argtypes = L.joint.argtypes; L.joint2.restype = None; L.dfe2.argtypes = L.dfe.argtypes; L.dfe2.restype = None
def joint2(z, mean, q, known, lag): a, b = np.ones(len(z)), np.ones(len(z)); L.joint2(len(z), P(np.ascontiguousarray(mean)), P(np.ascontiguousarray(q)), P(z), P(known), lag, P(a), P(b)); return a, b
def rot(y): u = y * np.exp(-.5j * np.angle(np.sum(y ** 2))); return np.ascontiguousarray(np.c_[u.real, u.imag])
def win(x, a, b): return np.lib.stride_tricks.sliding_window_view(x, 11)[a - 5:b - 5]
def feats2(z, s, a, b, F): return np.ascontiguousarray(np.c_[win(z[:, 0], a, b), win(z[:, 1], a, b), np.stack([s[a - 1 - r:b - 1 - r] for r in range(F)], 1)])
