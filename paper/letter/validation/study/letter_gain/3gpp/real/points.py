"""Where the saving comes from, a rule from information theory, and other costs of the decoder.
information rule: one physical number per decision, the mutual information that QPSK can carry at the estimated powers, averaged over the resource blocks, with a threshold. Before the simple decoding: interference as noise. Before the joint attempt and before giving up: joint detection, table over both powers, averaged over the angle between the cells. NB-IoT: interference and noise from the misfit to the nearest symbols (the best of three estimates on the threshold packets).
Before its decoding: the same with the powers and the misfit after the attempt. Inside the decoder: failed checks or path score, as in the decoder rule. 'lazy': only the decisions before and inside a decoding (Calvanese Strinati 2009 plus a known stopping rule).
Only: networks in some places, nothing skipped elsewhere. No cycles are charged for deciding, except to the complete network and linear rules. tune as in decide.py, over a wider range of prices so that every rule reaches the network's loss."""
from decide import *
WIDE = dict(nb=(2.5e6, 5e6, 10e6, *MU['nb']), rc=(12.5e6, 25e6, 50e6, *MU['rc']))
SETS = dict(nb=dict(before_decoding=(0, 2), inside_decoder=(4, 5), before_joint=(1, 3), all_but_joint=(0, 2, 4, 5)), rc=dict(before_decoding=(0, 3), inside_decoder=(1, 4), before_joint=(2,), all_but_joint=(0, 1, 3, 4)))
def _tables():
    g = np.random.default_rng(7); n = 4000; q = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / 2 ** .5; z = (g.normal(size=n) + 1j * g.normal(size=n)) / 2 ** .5; b = q[g.integers(0, 4, n)]; ph = np.exp(2j * np.pi * g.random(n)); D = np.arange(-20, 41, 2.); J = np.zeros((len(D), len(D) + 1))
    for i, s in enumerate(10 ** (D / 20)):
        for j, u in enumerate(np.r_[0, 10 ** (D / 20)]):
            y = s * q[0] + u * ph * b + z; e = -abs(y[:, None, None] - s * q[None, :, None] - u * ph[:, None, None] * q[None, None]) ** 2; m = e.max((1, 2), keepdims=True); p = np.exp(e - m).sum(2); J[i, j] = 2 + np.log2(p[:, 0] / p.sum(1)).mean()          # bits of the wanted symbol, the other symbol unknown
    return D, J
D_, J_ = _tables()
def mi(snr, inr=None):
    """powers over noise in dB -> bits per symbol"""
    a = np.clip((snr + 20) / 2, 0, len(D_) - 1.001); i = a.astype(int); f = a - i
    if inr is None: return J_[i, 0] * (1 - f) + J_[i + 1, 0] * f
    b = np.clip((inr + 20) / 2, 0, len(D_) - 1.001); j = b.astype(int); h = b - j; return (J_[i, 1 + j] * (1 - f) + J_[i + 1, 1 + j] * f) * (1 - h) + (J_[i, 2 + j] * (1 - f) + J_[i + 1, 2 + j] * f) * h
P = lambda l, k: 2. ** (np.asarray(l, float) / 256) / k; dB = lambda x: 10 * np.log10(np.maximum(x, 1e-9)); Z = lambda x: np.round(1e6 * x).astype(np.int64)
def info(w, d):
    b = best_path(w, d)
    if w == 'rc':
        u, a = d['b0'], d['bt'][:, :, 0]; h, v, n0 = P(u[:, :, 0], 12 * 2 ** 18), P(u[:, :, 1], 2 ** 20), P(u[:, :, 2], 2 ** 20); r, h2, g2 = np.maximum(P(a[:, :, 0], rc.ND * 2 ** 16), n0), P(a[:, :, 1], 12 * 2 ** 18), P(a[:, :, 2], 12 * 2 ** 18)
        one_, two_, aft = mi(dB(h / v)).mean(1), mi(dB(h / n0), dB((v - n0) / n0)).mean(1), mi(dB(h2 / r), dB(g2 / r)).mean(1); return [Z(one_), b[1], Z(two_), Z(aft), b[4]]
    f, a = d['f1'], d['f2']; h, n0 = P(f[:, 0], 160 * 2 ** 16), P(f[:, 2], 2 ** 20); v = np.maximum(P(f[:, 3], 160 * 2 ** 16), n0); r, h2, g2 = np.maximum(P(a[:, :, 0], 160 * 2 ** 16), n0[:, None]), P(a[:, :, 1], 12 * 2 ** 18), P(a[:, :, 2], 12 * 2 ** 18)
    two_ = Z(mi(dB(h / n0), dB((v - n0) / n0))); return [Z(mi(dB(h / v))), two_, Z(mi(dB(h2 / r), dB(g2 / r))), np.repeat(two_[:, None], 4, 1), b[4], b[5]]
def only(s, keep): return [v if i in keep else np.zeros_like(v) for i, v in enumerate(s)]
def lazy(w): return SETS[w]['all_but_joint']

