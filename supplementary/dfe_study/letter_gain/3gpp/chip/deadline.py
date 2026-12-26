"""The integer receiver of rx.h under a deadline: a decoding counts only if it ends within B cycles after the block has arrived; a decoding or a new attempt is started only if it can still end in time. Selector and cycles as in rx_sel.py."""
from rx_sel import *; LO = -2 ** 31
def run_deadline(s, ok, t, C, sel, B, first=True):
    """-> correct, cycles used. sel: 1 with a selector (its cost is charged), 0 without; first: without a selector, is the simple stage decoded?"""
    p1, pany, pc, pm, q0, qd = s; n = len(ok); simple, feat1, judge, r1, peek, r3, joint, feat2 = C; peek, judge, feat1 = sel * peek, sel * judge, sel * feat1; dec = r1 + peek + judge + r3; T = np.full(n, simple + feat1 + judge)
    f = (p1 >= t[0]) & (T + dec <= B) & bool(first); T += f * (r1 + peek + judge); full = f & (q0 >= t[4]); T += full * r3; good = full & ok[:, 0]; T += ~good * judge; live = ~good & (pany >= t[1])
    for i in range(4):
        live = live & (T + joint + feat2 + judge + dec <= B); T += live * (joint + feat2 + judge); d = live & (pc[:, i] >= t[2]); T += d * (r1 + peek + judge); fl = d & (qd[:, i] >= t[5]); T += fl * r3; w = fl & ok[:, i + 1]; good = good | w; live = live & ~w
        if i < 3: T += live * judge; live = live & (pm[:, i] >= t[3])
    return good, T
def tune(s, ok, C, B, starts, mu):
    """thresholds for one deadline: least mean of cycles + mu * lost blocks, the search of rx_sel.curve from several starts"""
    q = np.r_[.001, .002, .004, .007, .01, .015, .02, .03, .04, .05, .065, .08, .1, .12, .14, .16, .18, .2, .225, .25, .275, .3, .33, .36, .4, .45, .5, .6, .7, .8, .9, 1]; G = [np.r_[LO, np.quantile(v, q).astype(np.int64) + (q == 1)] for v in s]; f = lambda u: (lambda r: r[1].mean() + mu * (1 - r[0].mean()))(run_deadline(s, ok, u, C, 1, B)); best = None
    for t in starts:
        b = f(t); t = list(t)
        while True:
            b0 = b
            for i in range(6):
                for g in G[i]:
                    u = t[:i] + [int(g)] + t[i + 1:]; w = f(u)
                    if w < b - 1e-6: b, t = w, u
            if b > b0 * .9999: break
        if best is None or b < best[0]: best = (b, t)
    return best[1]
