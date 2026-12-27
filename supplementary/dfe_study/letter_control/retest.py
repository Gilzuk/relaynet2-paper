"""Part F of PROTOCOL.md. Usage: python retest.py WORKDIR first|second family|own -> retest_{channel}_{part}.csv, ..._tuning.csv"""
import sys
CH, PART = sys.argv[2:4]; sys.argv[2] = f'{CH}_{PART}'
import base; from small_train import channel as channel1
import second as S, amount as A, output as O
from base import *
base.channel = A.channel = channel1 if CH == 'first' else S.channel2
RULE = O.RULE; G1 = (.001, .003, .01, .03, .1, .3, 1.); grid = lambda r: O.G2 if r == 'adam' else G1; GA = (.0003, .001, .003, .01, .03, .1, .3); PIL = (4096, 65536, 1048576)
ADAM = [(b, e) for b in (64, 256, 1024) for e in (.0003, .001, .003, .01)]; ADAPT = ('linear', 'tanh', 'logistic'); K = 10 ** 7 * (4 if CH == 'first' else 5); rate = S.rate
def off_fit(q, b, e): X, Y = A.family(q); return A.adam(X, Y, q + 3000, 30, e, b) + (np.linalg.lstsq(X, Y, rcond=None)[0],)
def off_tune(j): W, v, _ = off_fit(*j); return np.mean([rate(s, z, W, v) for s, z in TB], 0)
def off_go(q): return off_fit(q, *BEST)
def fam_tune(j): q, r, mu = j; X, Y = A.family(q); W, v = O.train(X, Y, r, mu, 30, q); return np.mean([rate(s, z, W, v) for s, z in TB], 0)
def fam_fit(j):
    q, r, mu = j
    if r == 'offline': W, v = OFF[q - 6101][:2]
    else: X, Y = A.family(q); W, v = O.train(X, Y, r, mu, 30, q)
    return W, v, A.closest(np.concatenate([go(s, z, W, v, ns=2000)[1] for s, z in FB]))
def fam_test(b): s, z = block(K + 500000 + b, 10); return [A.scores(s, z, W, v, B, 205) + [go(s, z, OFF[i % 40][2][None], one, 2)[0]] for i, (W, v, B) in enumerate(M)]
def adapt(X, Y, q, r, mu):
    W, v = OFF[q][0].copy(), OFF[q][1].copy(); x, y = np.ascontiguousarray(X[-4096:]), Y[-4096:].copy()
    if r == 'linear': h = np.tanh(x @ W.T) @ v; v *= (h @ y) / (h @ h)
    m, s, T = np.zeros(168), np.zeros(168), np.zeros(1); O.tr(4096, ptr(x), ptr(y), None, RULE.index(r), mu, ptr(W), ptr(v), ptr(m), ptr(s), ptr(T)); return W, v
def nlms(X, Y, q, mu):
    w = OFF[q][2].copy()
    for x, y in zip(X[-4096:], Y[-4096:]): w += mu * (y - w @ x) / (x @ x + .01) * x
    return w[None]
def own_tune(b):
    X, Y, s, z = A.own_data(K + 600000 + b); f = lambda W, v, act=1: (lambda a: a[0] / a[1])(go(s, z, W, v, act, P=16, start=20016))
    return ([[[f(*O.train(X[-N:], Y[-N:], r, mu, 1, b)) for mu in grid(r)] for N in PIL] for r in RULE], [[f(*adapt(X, Y, b, r, mu)) for mu in GA] for r in ADAPT], [f(nlms(X, Y, b, mu), one, 2) for mu in GA])
def own_test(b):
    X, Y, s, z = A.own_data(K + 700000 + b); q = b % 40; o = [A.own_eval(*O.train(X[-N:], Y[-N:], r, mu, 1, b), s, z) for (r, N), mu in PICK]
    for w in [np.linalg.lstsq(X[-N:], Y[-N:], rcond=None)[0][None] for N in (4096, 1048576)] + [OFF[q][2][None], nlms(X, Y, q, MUL)]: e = go(s, z, w, one, 2, P=16, start=20016)[0]; o.append([e, 0, e, 0])
    return o + [A.own_eval(*OFF[q][:2], s, z), A.own_eval(*adapt(X, Y, q, *AB), s, z)]
if __name__ == '__main__':
    fam = PART == 'family'; g = np.random.default_rng(16); wb = g.multinomial(200, np.full(200, .005), 10000) / 200; wr = g.multinomial(40, np.full(40, .025), 10000) / 40; TB = [block(K + 800000 + b, 10) for b in range(40)]; FB = [block(K + 400000 + b, 10) for b in range(20)]; Q = range(6101, 6141); T5 = range(6141, 6146); tune = []
    with Pool(4) as p: t = np.array(p.map(off_tune, [(q, *a) for a in ADAM for q in T5], chunksize=1)).reshape(12, 5, 2).mean(1)
    BEST = ADAM[t[:, 0].argmin()]; tune += [dict(what=f'offline, batch {b}', step=e, ber=x[0]) for (b, e), x in zip(ADAM, t)]; print('offline batch, step', BEST, flush=True)
    with Pool(4) as p: OFF = p.map(off_go, Q, chunksize=1)
    if fam:
        with Pool(4) as p: t = np.array(p.map(fam_tune, [(q, r, m) for r in RULE for m in grid(r) for q in T5], chunksize=1)).reshape(4, 7, 5, 2).mean(2)
        tune += [dict(what=f'{r}, 30 passes', step=m, ber=t[i, j, 0]) for i, r in enumerate(RULE) for j, m in enumerate(grid(r))]
        PICK = [(r, grid(r)[np.nanargmin(t[i, :, 0])]) for i, r in enumerate(RULE)] + [('offline', BEST[1])]; names = [(f'{r}, 30 passes', m) for r, m in PICK]
        with Pool(4) as p: M = p.map(fam_fit, [(q, r, m) for r, m in PICK for q in Q], chunksize=1)
        with Pool(4) as p: E = np.array(p.map(fam_test, range(200), chunksize=2), float).reshape(200, 5, 40, 5) / 19790
        bt = lambda x: ((wb @ x) * wr).sum(1); REF = dict(ls=E[:, 0, :, 4])
    else:
        with Pool(4) as p: R = p.map(own_tune, range(40), chunksize=1)
        t, u, w = (np.array([r[i] for r in R]).mean(0) for i in range(3)); i, j = np.unravel_index(u.argmin(), u.shape); AB = (ADAPT[i], GA[j]); MUL = GA[w.argmin()]; print('adaptation', AB, 'linear DFE', MUL, flush=True)
        tune += [dict(what=f'{r}, {N} pilots', step=m, ber=t[i, l, j]) for i, r in enumerate(RULE) for l, N in enumerate(PIL) for j, m in enumerate(grid(r))] + [dict(what=f'offline adapted, {r}', step=m, ber=u[i, j]) for i, r in enumerate(ADAPT) for j, m in enumerate(GA)] + [dict(what='linear DFE adapted', step=m, ber=w[j]) for j, m in enumerate(GA)]
        PICK = [((r, N), grid(r)[np.nanargmin(t[i, l])]) for i, r in enumerate(RULE) for l, N in enumerate(PIL)]
        with Pool(4) as p: E = np.array(p.map(own_test, range(200), chunksize=1), float) / (70066 - 5 - 20016)
        bt = lambda x: wb @ x; names = [(f'{r}, {N} pilots', m) for (r, N), m in PICK] + [('least squares, 4096 pilots', 0), ('least squares, 1048576 pilots', 0), ('linear DFE, family data, frozen', 0), ('linear DFE, family data, adapted on 4096 pilots', MUL), ('offline network, frozen', BEST[1]), (f'offline network, adapted on 4096 pilots, {AB[0]}', AB[1])]
        REF = dict(ls4096=E[:, 12, 0], linear_adapted=E[:, 15, 0])
    pd.DataFrame(tune).to_csv(HERE / f'retest_{CH}_{PART}_tuning.csv', index=False, float_format='%.6g'); rows = []; ci = lambda x: np.quantile(x, [.025, .975])
    for i, (a, m) in enumerate(names):
        x, c = E[:, i, ..., 0], E[:, i, ..., 2]; l, h = ci(bt(x) / bt(c) - 1); r = dict(training=a, step=m, ber=x.mean(), ber_closest=c.mean(), relative=x.mean() / c.mean() - 1, lo=l, hi=h, closest=E[:, i, ..., 1].mean(), nonlinear=bool(h < -.05))
        for k, y in REF.items(): l, h = ci(bt(x - y)); r.update({f'minus_{k}': (x - y).mean(), f'{k}_lo': l, f'{k}_hi': h})
        rows.append(r)
    if fam: print('least squares, family data', REF['ls'].mean())
    d = pd.DataFrame(rows); d.to_csv(HERE / f'retest_{CH}_{PART}.csv', index=False, float_format='%.6g'); print(d.to_string())
