"""Part B of PROTOCOL.md. Usage: python online.py WORKDIR -> online.csv, online_tuning.csv"""
from base import *
M0, M1, P = (.01, .03, .1, .3, .5), (0., .003, .01, .03, .1), 4096
U, V = weights(12); g = np.random.default_rng([20261226, 12, 13])
ST = dict(archive=(.01 * np.sin(np.outer(np.arange(1, 13), np.arange(1, 14)) * 1.61803398875), np.full(12, 1 / 12)), random=(g.uniform(-1, 1, (12, 13)) / np.sqrt(13), g.uniform(-1, 1, 12) / np.sqrt(12)))
RX = [('linear DFE', 'zero', 2), ('linear DFE', 'LS', 2)] + [(k, s, a) for k, a in (('12 tanh', 1), ('12 without tanh', 0)) for s in ('archive', 'random', 'offline')]
def job(j):
    b, cfg = j; s, z = block(b, 10); s = s * np.sign(z[:P] @ s[:P]); r = b % 200; o = []
    for (k, st, act), m0, m1 in cfg:
        if act == 2: W, v = (np.zeros((1, 13)) if st == 'zero' else LS[r][None]), one
        else: W, v = (U[r], V[r]) if st == 'offline' else ST[st]
        o.append(go(s, z, W, v, act, P, P, int(st == 'offline'), m0, m1)[:3])
    return o
if __name__ == '__main__':
    cfg = [(r, a, c) for r in RX for a in M0 for c in M1]
    with Pool(4) as p: T = np.array(p.map(job, [(31200000 + b, cfg) for b in range(200)], chunksize=2), float)
    T = (T[..., 0] / T[..., 1]).mean(0).reshape(len(RX), 5, 5); pick = []
    pd.DataFrame([dict(receiver=r[0], start=r[1], pilot_step=a, decision_step=c, ber=T[i, x, y]) for i, r in enumerate(RX) for x, a in enumerate(M0) for y, c in enumerate(M1)]).to_csv(HERE / 'online_tuning.csv', index=False, float_format='%.6g')
    for i, r in enumerate(RX): x, y = np.unravel_index(T[i].argmin(), (5, 5)); pick.append((r, M0[x], M1[y]))
    pick += [(('linear DFE', 'LS', 2), 0., 0.), (('12 tanh', 'offline', 1), 0., 0.)]
    with Pool(4) as p: E = np.array(p.map(job, [(31300000 + b, pick) for b in range(1000)], chunksize=5), float)
    w = np.random.default_rng(12).multinomial(1000, np.full(1000, .001), 10000) / 1000; e = E[..., 0] / E[..., 1]; f = E[..., 2] / E[..., 1]; rows = []
    ci = lambda x: np.quantile(w @ x, [.025, .975])
    for i, (r, a, c) in enumerate(pick):
        d = e[:, i] - e[:, 0]
        rows.append(dict(receiver=r[0], start=r[1], frozen=i >= len(RX), pilot_step=a, decision_step=c, ber=e[:, i].mean(), minus_linear=d.mean(), lo=ci(d)[0], hi=ci(d)[1], differs=f[:, i].mean(), f_lo=ci(f[:, i])[0], f_hi=ci(f[:, i])[1]))
    pd.DataFrame(rows).to_csv(HERE / 'online.csv', index=False, float_format='%.6g'); print(pd.DataFrame(rows).to_string())
