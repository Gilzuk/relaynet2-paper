"""Part D of PROTOCOL.md. Usage: python output.py WORKDIR family|own -> output_{family,own}.csv, output_{family,own}_tuning.csv"""
import amount as A
from base import *
RULE = ('linear', 'tanh', 'logistic', 'adam'); G1 = (.0003, .001, .003, .01, .03, .1, .3); G2 = (.00001, .00003, .0001, .0003, .001, .003, .01)
grid = lambda r: G2 if r == 'adam' else G1; PASS = (1, 30, 300); PIL = (4096, 65536, 1048576)
so = HERE / f'rules_{sys.argv[2]}.so'; subprocess.run(f'g++ -O3 -march=native -ffast-math -fopenmp-simd -shared -fPIC {HERE}/rules.cpp -o {so} -lmvec -lm'.split(), check=True)
tr = ct.CDLL(str(so))['pass']; tr.restype = None; tr.argtypes = [ct.c_long] + [ct.c_void_p] * 3 + [ct.c_int, ct.c_double] + [ct.c_void_p] * 5
def train(X, Y, rule, mu, passes, seed, at=None):
    W, v = (np.array(a, order='C') for a in A.START['random']); m, s, T = np.zeros(168), np.zeros(168), np.zeros(1); g = np.random.default_rng([seed, 5]); out = []
    for k in range(1, passes + 1):
        o = g.permutation(len(Y)) if passes > 1 or at else None
        tr(len(Y), ptr(X), ptr(Y), ptr(o), RULE.index(rule), mu, ptr(W), ptr(v), ptr(m), ptr(s), ptr(T))
        if at and k in at: out.append((W.copy(), v.copy()))
    return out if at else (W, v)
def fam_tune(j):
    seed, r, mu = j; X, Y = A.family(seed); o = []
    for W, v in train(X, Y, r, mu, 300, seed, PASS):
        a = np.array([go(s, z, W, v) for s, z in TB]).sum(0); o.append([a[0] / a[1], a[2] / a[1]])
    return o
def fam_fit(j):
    seed, r, mu, k = j; X, Y = A.family(seed); W, v = train(X, Y, r, mu, k, seed, (k,))[0]
    return W, v, A.closest(np.concatenate([go(s, z, W, v, ns=2000)[1] for s, z in FB]))
def fam_test(b): s, z = block(32500000 + b, 10); return [A.scores(s, z, W, v, B, 205) for W, v, B in M]
def own_tune(b):
    X, Y, s, z = A.own_data(32600000 + b); f = lambda m: (lambda a: [a[0] / a[1], a[2] / a[1]])(go(s, z, *m, P=16, start=20016))
    return [[[f(train(X[-N:], Y[-N:], r, mu, 1, b)) for mu in grid(r)] for N in PIL] for r in RULE]
def own_test(b):
    X, Y, s, z = A.own_data(32700000 + b); o = [A.own_eval(*train(X[-N:], Y[-N:], r, mu, 1, b), s, z) for (r, N), mu in PICK]
    for N in (4096, 1048576): e = go(s, z, np.linalg.lstsq(X[-N:], Y[-N:], rcond=None)[0][None], one, 2, P=16, start=20016); o.append([e[0], 0, e[0], 0])
    U, V = OFF[0][b].copy(), OFF[1][b].copy(); o.append(A.own_eval(U, V, s, z)); q = np.tanh(X[-4096:] @ U.T) @ V; V *= (q @ Y[-4096:]) / (q @ q)
    x, y = np.ascontiguousarray(X[-4096:]), Y[-4096:].copy(); A.tr(4096, ptr(x), ptr(y), None, 12, .01, ptr(U), ptr(V)); o.append(A.own_eval(U, V, s, z)); return o
if __name__ == '__main__':
    mode = sys.argv[2]; g = np.random.default_rng(14); wb = g.multinomial(200, np.full(200, .005), 10000) / 200; amt = PASS if mode == 'family' else PIL; unit = 'passes' if mode == 'family' else 'pilots'
    if mode == 'family':
        TB = [block(32800000 + b, 10) for b in range(40)]; FB = [block(32400000 + b, 10) for b in range(20)]
        with Pool(4) as p: T = np.array(p.map(fam_tune, [(q, r, m) for r in RULE for m in grid(r) for q in range(4141, 4146)], chunksize=1)).reshape(4, 7, 5, 3, 2).mean(2).transpose(0, 2, 1, 3)
    else:
        with Pool(4) as p: T = np.array(p.map(own_tune, range(40), chunksize=1)).mean(0)
    pd.DataFrame([{'rule': r, unit: k, 'step': m, 'ber': T[i, l, j, 0], 'small_signal': T[i, l, j, 1]} for i, r in enumerate(RULE) for l, k in enumerate(amt) for j, m in enumerate(grid(r))]).to_csv(HERE / f'output_{mode}_tuning.csv', index=False, float_format='%.6g')
    PICK = [((r, k), grid(r)[T[i, l, :, 0].argmin()]) for i, r in enumerate(RULE) for l, k in enumerate(amt)]; print(PICK, flush=True); names = [(f'{r}, {k} {unit}', m) for (r, k), m in PICK]
    if mode == 'family':
        with Pool(4) as p: M = p.map(fam_fit, [(q, r, m, k) for (r, k), m in PICK for q in range(4101, 4141)], chunksize=1)
        with Pool(4) as p: E = np.array(p.map(fam_test, range(200), chunksize=2), float).reshape(200, 12, 40, 4)
        wr = g.multinomial(40, np.full(40, .025), 10000) / 40; ci = lambda x: np.quantile(((wb @ x) * wr).sum(1), [.025, .975]); n = 19790
    else:
        OFF = weights(12)
        with Pool(4) as p: E = np.array(p.map(own_test, range(200), chunksize=1), float)
        ci = lambda x: np.quantile(wb @ x, [.025, .975]); n = 70066 - 5 - 20016; names += [('least squares, 4096 pilots', 0), ('least squares, 1048576 pilots', 0), ('offline network, frozen', 0), ('offline network, adapted on 4096 pilots', .01)]
    rows = []; ref = 0 if mode == 'family' else 13
    for i, (a, m) in enumerate(names):
        d = (E[:, i, ..., 0] - E[:, ref, ..., 0]) / n; r = A.row(a, '', m, E[:, i], n, ci); r.pop('start'); rows.append({**r, 'minus_reference': d.mean(), 'r_lo': ci(d)[0], 'r_hi': ci(d)[1]})
    d = pd.DataFrame(rows); d.to_csv(HERE / f'output_{mode}.csv', index=False, float_format='%.6g'); print('reference:', names[ref][0]); print(d.to_string())
