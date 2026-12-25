"""Part E of PROTOCOL.md. Usage: python second.py WORKDIR second_family|second_own -> second_{family,own}.csv, ..._tuning.csv"""
import base, amount as A, output as O
from base import *
RULE, grid = O.RULE, O.grid; PASS = (1, 30); PIL = (4096, 65536, 1048576); RUNS = range(5101, 5141)
def channel2(g, n, snr, case=''):
    x = g.choice([-1., 1.], n); s = np.cumprod(x); h = np.array([g.uniform(.3, .6), 1., g.uniform(.3, .6)]); h /= np.linalg.norm(h)
    u = np.convolve(s, h)[:n]; ph = g.uniform(0, 2 * np.pi)
    return x, s, u * np.exp(1j * ph) + np.sqrt(.5 * 10 ** (-snr / 10)) * (g.normal(size=n) + 1j * g.normal(size=n)), ph
base.channel = A.channel = channel2
rate = lambda s, z, W, v, **k: (lambda a: [a[0] / a[1], a[2] / a[1]])(go(s, z, W, v, **k))
def offline(q): X, Y = A.family(q); return A.adam(X, Y, q + 3000, 30, .003, 1024) + (np.linalg.lstsq(X, Y, rcond=None)[0],)
def fam_tune(j):
    q, r, mu = j; X, Y = A.family(q); return [np.mean([rate(s, z, W, v) for s, z in TB], 0) for W, v in O.train(X, Y, r, mu, 30, q, PASS)]
def fam_fit(j):
    q, r, mu, k = j
    if r == 'offline': W, v = OFF[q - 5101][:2]
    else: X, Y = A.family(q); W, v = O.train(X, Y, r, mu, k, q, (k,))[0]
    return W, v, A.closest(np.concatenate([go(s, z, W, v, ns=2000)[1] for s, z in FB]))
def fam_test(b): s, z = block(33500000 + b, 10); return [A.scores(s, z, W, v, B, 205) + [go(s, z, OFF[i % 40][2][None], one, 2)[0]] for i, (W, v, B) in enumerate(M)]
def own_tune(b):
    X, Y, s, z = A.own_data(33600000 + b); return [[[rate(s, z, *O.train(X[-N:], Y[-N:], r, mu, 1, b), P=16, start=20016) for mu in grid(r)] for N in PIL] for r in RULE]
def own_test(b):
    X, Y, s, z = A.own_data(33700000 + b); o = [A.own_eval(*O.train(X[-N:], Y[-N:], r, mu, 1, b), s, z) for (r, N), mu in PICK]
    for N in (4096, 1048576): e = go(s, z, np.linalg.lstsq(X[-N:], Y[-N:], rcond=None)[0][None], one, 2, P=16, start=20016); o.append([e[0], 0, e[0], 0])
    U, V = OFF[b % 40][0].copy(), OFF[b % 40][1].copy(); o.append(A.own_eval(U, V, s, z)); q = np.tanh(X[-4096:] @ U.T) @ V; V *= (q @ Y[-4096:]) / (q @ q)
    x, y = np.ascontiguousarray(X[-4096:]), Y[-4096:].copy(); A.tr(4096, ptr(x), ptr(y), None, 12, .01, ptr(U), ptr(V)); o.append(A.own_eval(U, V, s, z)); return o
if __name__ == '__main__':
    fam = sys.argv[2] == 'second_family'; amt, unit = (PASS, 'passes') if fam else (PIL, 'pilots'); g = np.random.default_rng(15); wb = g.multinomial(200, np.full(200, .005), 10000) / 200; wr = g.multinomial(40, np.full(40, .025), 10000) / 40
    with Pool(4) as p: OFF = p.map(offline, RUNS, chunksize=1)
    if fam:
        TB = [block(33800000 + b, 10) for b in range(40)]; FB = [block(33400000 + b, 10) for b in range(20)]
        with Pool(4) as p: T = np.array(p.map(fam_tune, [(q, r, m) for r in RULE for m in grid(r) for q in range(5141, 5146)], chunksize=1)).reshape(4, 7, 5, 2, 2).mean(2).transpose(0, 2, 1, 3)
    else:
        with Pool(4) as p: T = np.array(p.map(own_tune, range(40), chunksize=1)).mean(0)
    pd.DataFrame([{'rule': r, unit: k, 'step': m, 'ber': T[i, l, j, 0], 'small_signal': T[i, l, j, 1]} for i, r in enumerate(RULE) for l, k in enumerate(amt) for j, m in enumerate(grid(r))]).to_csv(HERE / f'{sys.argv[2]}_tuning.csv', index=False, float_format='%.6g')
    PICK = [((r, k), grid(r)[T[i, l, :, 0].argmin()]) for i, r in enumerate(RULE) for l, k in enumerate(amt)]; names = [(f'{r}, {k} {unit}', m) for (r, k), m in PICK]; rows = []
    if fam:
        names += [('offline network, frozen', .003)]
        with Pool(4) as p: M = p.map(fam_fit, [(q, r, m, k) for (r, k), m in PICK for q in RUNS] + [(q, 'offline', 0, 0) for q in RUNS], chunksize=1)
        with Pool(4) as p: E = np.array(p.map(fam_test, range(200), chunksize=2), float).reshape(200, 9, 40, 5)
        ci = lambda x: np.quantile(((wb @ x) * wr).sum(1), [.025, .975]); n = 19790; REF = [('ls', E[:, 0, :, 4])]; E = E[..., :4]
    else:
        with Pool(4) as p: E = np.array(p.map(own_test, range(200), chunksize=1), float)
        ci = lambda x: np.quantile(wb @ x, [.025, .975]); n = 70066 - 5 - 20016; names += [('least squares, 4096 pilots', 0), ('least squares, 1048576 pilots', 0), ('offline network, frozen', 0), ('offline network, adapted on 4096 pilots', .01)]
        REF = [('ls4096', E[:, 12, 0]), ('ls1M', E[:, 13, 0])]
    for i, (a, m) in enumerate(names):
        r = A.row(a, '', m, E[:, i], n, ci); r.pop('start')
        for k, x in REF: d = (E[:, i, ..., 0] - x) / n; r.update({f'minus_{k}': d.mean(), f'{k}_lo': ci(d)[0], f'{k}_hi': ci(d)[1]})
        rows.append(r)
    if fam: print('least squares, family data', REF[0][1].mean() / n)
    d = pd.DataFrame(rows); d.to_csv(HERE / f'{sys.argv[2]}.csv', index=False, float_format='%.6g'); print(d.to_string())
