"""Part C of PROTOCOL.md. Usage: python amount.py WORKDIR family|own -> amount_{family,own}.csv, amount_{family,own}_tuning.csv"""
from base import *
from small_train import features
MU = (.003, .01, .03, .1, .3); AD = [(e, r) for e in (30, 300, 1000) for r in (.001, .003, .01)]; OWN = ((4096, 1), (4096, 30), (4096, 300), (65536, 1), (1048576, 1)); PASS = (1, 30, 300)
so = HERE / f'trainer_{sys.argv[2]}.so'; subprocess.run(f'g++ -O3 -march=native -ffast-math -fopenmp-simd -shared -fPIC {HERE}/trainer.cpp -o {so} -lmvec -lm'.split(), check=True)
tr = ct.CDLL(str(so))['pass']; tr.restype = None; tr.argtypes = [ct.c_long] + [ct.c_void_p] * 3 + [ct.c_int, ct.c_double] + [ct.c_void_p] * 2
g0 = np.random.default_rng([20261226, 12, 13]); START = dict(archive=(.01 * np.sin(np.outer(np.arange(1, 13), np.arange(1, 14)) * 1.61803398875), np.full(12, 1 / 12)), random=(g0.uniform(-1, 1, (12, 13)) / np.sqrt(13), g0.uniform(-1, 1, 12) / np.sqrt(12)))
def online(X, Y, how, mu, passes, seed, shuffle, at=()):
    W, v = (np.array(a, order='C') for a in START[how]); g = np.random.default_rng([seed, 5]); out = []
    for k in range(1, passes + 1):
        o = g.permutation(len(Y)) if shuffle else None
        tr(len(Y), ptr(X), ptr(Y), ptr(o), 12, mu, ptr(W), ptr(v))
        if k in at: out.append((W.copy(), v.copy()))
    return out if at else (W, v)
def adam(X, Y, seed, epochs, rate, batch, linear=False):
    g = np.random.default_rng(seed); X = X.astype('f'); Y = Y.astype('f')[:, None]; D, H = 13, 12
    w = np.concatenate([g.uniform(-1 / np.sqrt(f), 1 / np.sqrt(f), f * h) for f, h in [(D, H), (H, 1)]]).astype('f'); U = w[:D * H].reshape(D, H); V = w[D * H:].reshape(H, 1); m = np.zeros_like(w); v = m.copy(); t = 0
    for _ in range(epochs):
        o = g.permutation(len(Y))
        for i in range(0, len(o), batch):
            a, b = X[o[i:i + batch]], Y[o[i:i + batch]]; h = np.tanh(a @ U); p = h @ V if linear else np.tanh(h @ V); d = 2 / len(a) * (p - b) * (1 if linear else 1 - p * p)
            G = np.concatenate([(a.T @ ((d @ V.T) * (1 - h * h))).ravel(), (h.T @ d).ravel()]); t += 1
            m = .9 * m + .1 * G; v = .999 * v + .001 * G ** 2; w -= rate * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-8)
    assert np.isfinite(w).all(); return U.T.astype(float).copy(), V[:, 0].astype(float).copy()
def closest(D):
    X, d = D[:, :13], D[:, 13]; w = np.linalg.lstsq(X, d, rcond=None)[0]; lam = 1e-6 * len(d); f = lambda w: np.logaddexp(0, -d * (X @ w)).sum() + lam / 2 * w @ w
    for _ in range(100):
        p = 1 / (1 + np.exp(np.clip(d * (X @ w), -500, 500))); g = -X.T @ (d * p) + lam * w; step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + lam * np.eye(13), g); t = 1.; f0 = f(w)
        while f(w - t * step) > f0 and t > 1e-6: t /= 2
        w = w - t * step
        if t * abs(step).max() < 1e-8 * abs(w).max(): break
    return w
def family(seed):
    g = np.random.default_rng(seed); X, Y = [], []
    for snr, total in zip([5, 10, 15], [53334, 53333, 53333]):
        for j in range(4):
            _, s, y, ph = channel(g, total // 4 + int(j < total % 4), snr); X.append(np.c_[features(y, ph), np.r_[1., s[:-1]], np.r_[1., 1., s[:-2]]]); Y.append(s)
    return np.ascontiguousarray(np.concatenate(X)), np.concatenate(Y)
def scores(s, z, W, v, B, start, P=0):
    a = go(s, z, W, v, P=P, start=start, B=B); return [a[0], a[3], go(s, z, B[None], one, 2, P=P, start=start)[0], a[2]]
F_TEST = [(f'online rule, {k} passes', st) for st in START for k in PASS] + [('Adam, 30 passes', 'random'), ('Adam, 1 pass', 'random'), ('Adam, 30 passes, linear output', 'random')]
def fam_tune(j):
    seed, how, mu = j; X, Y = family(seed); o = []
    for W, v in online(X, Y, how, mu, 300, seed, True, PASS):
        a = np.array([go(s, z, W, v) for s, z in TB]).sum(0); o.append([a[0] / a[1], a[2] / a[1]])
    return o
def fam_fit(j):
    kind, seed, how, mu, passes = j; X, Y = family(seed)
    if kind == 'online': W, v = online(X, Y, how, mu, passes, seed, True)
    elif kind == 'archive': f = weights(12); W, v = f[0][seed - 4101], f[1][seed - 4101]
    else: W, v = adam(X, Y, seed + 3000, passes, .003, 1024, how == 'linear')
    return W, v, closest(np.concatenate([go(s, z, W, v, ns=2000)[1] for s, z in FB]))
def fam_test(b): s, z = block(31500000 + b, 10); return [scores(s, z, W, v, B, 205) + [go(s, z, LS[i % 40][None], one, 2)[0]] for i, (W, v, B) in enumerate(M)]
def own_data(seed):
    n = 1048576 + 70100; _, s, y, _ = channel(np.random.default_rng(seed), n, 10); z = np.ascontiguousarray((y * np.exp(-.5j * np.angle(np.sum(y[:20] ** 2)))).real); T = 1048576 + 50
    s = s * np.sign(z[T - 4096:T] @ s[T - 4096:T]); X = np.ascontiguousarray(np.c_[np.lib.stride_tricks.sliding_window_view(z, 11)[T - 1048576 - 5:T - 5], s[T - 1048577:T - 1], s[T - 1048578:T - 2]]); return X, s[T - 1048576:T].copy(), s[T - 16:].copy(), z[T - 16:].copy()
def own_eval(W, v, s, z):
    B = closest(go(s, z, W, v, P=16, start=16, ns=20000)[1]); r = scores(s, z, W, v, B, 20016, 16); return r
def own_tune(b):
    X, Y, s, z = own_data(31600000 + b); f = lambda m: (lambda a: [a[0] / a[1], a[2] / a[1]])(go(s, z, *m, P=16, start=20016)); o = [f(online(X[-N:], Y[-N:], how, mu, k, b, k > 1)) for how in START for N, k in OWN for mu in MU]
    return o + [f(adam(X[-4096:], Y[-4096:], b + 7000, e, r, 256)) for e, r in AD]
def own_test(b):
    X, Y, s, z = own_data(31700000 + b); o = [own_eval(*online(X[-N:], Y[-N:], how, mu, k, b, k > 1), s, z) for (how, N, k), mu in PICK]
    o += [own_eval(*adam(X[-4096:], Y[-4096:], b + 7000, *APICK, 256), s, z), own_eval(*adam(X[-65536:], Y[-65536:], b + 7000, 30, .003, 1024), s, z)]
    for N in (4096, 65536, 1048576): e = go(s, z, np.linalg.lstsq(X[-N:], Y[-N:], rcond=None)[0][None], one, 2, P=16, start=20016); o.append([e[0], 0, e[0], 0])
    return o
def row(name, how, step, x, n, ci):
    r = x / n; d = r[..., 0] - r[..., 2]; return dict(training=name, start=how, step=step, ber=r[..., 0].mean(), ber_closest=r[..., 2].mean(), net_minus_closest=d.mean(), lo=ci(d)[0], hi=ci(d)[1], closest=r[..., 1].mean(), closest_lo=ci(r[..., 1])[0], closest_hi=ci(r[..., 1])[1], small_signal=r[..., 3].mean(), nonlinear=bool(r[..., 1].mean() > .002 and ci(d)[1] < 0))
if __name__ == '__main__':
    mode = sys.argv[2]; rows = []; g = np.random.default_rng(13)
    if mode == 'family':
        TB = [block(31800000 + b, 10) for b in range(40)]; FB = [block(31400000 + b, 10) for b in range(20)]
        with Pool(4) as p: T = np.array(p.map(fam_tune, [(q, h, m) for h in START for m in MU for q in range(4141, 4151)], chunksize=1)).reshape(2, 5, 10, 3, 2).mean(2)
        pd.DataFrame([dict(start=h, passes=k, step=m, ber=T[i, j, l, 0], small_signal=T[i, j, l, 1]) for i, h in enumerate(START) for l, k in enumerate(PASS) for j, m in enumerate(MU)]).to_csv(HERE / 'amount_family_tuning.csv', index=False, float_format='%.6g')
        mu = [MU[T[i, :, l, 0].argmin()] for i in range(2) for l in range(3)]; print('steps', mu, flush=True); Q = range(4101, 4141)
        jobs = [('online', q, h, mu[3 * i + l], k) for i, h in enumerate(START) for l, k in enumerate(PASS) for q in Q] + [('archive', q, '', 0, 0) for q in Q] + [('adam', q, '', 0, 1) for q in Q] + [('adam', q, 'linear', 0, 30) for q in Q]
        with Pool(4) as p: M = p.map(fam_fit, jobs, chunksize=1)
        with Pool(4) as p: E = np.array(p.map(fam_test, range(200), chunksize=2), float).reshape(200, 9, 40, 5)
        wb = g.multinomial(200, np.full(200, .005), 10000) / 200; wr = g.multinomial(40, np.full(40, .025), 10000) / 40; ci = lambda x: np.quantile(((wb @ x) * wr).sum(1), [.025, .975])
        for i, (n, h) in enumerate(F_TEST): rows.append({**row(n, h, (mu + [.003] * 3)[i], E[:, i], 19790, ci), 'ber_ls': E[:, i, :, 4].mean() / 19790})
    else:
        with Pool(4) as p: T = np.array(p.map(own_tune, range(40), chunksize=1)).mean(0); A = T[50:]; T = T[:50].reshape(2, 5, 5, 2)
        pd.DataFrame([dict(rule='online', start=h, pilots=N, passes=k, step=m, ber=T[i, l, j, 0], small_signal=T[i, l, j, 1]) for i, h in enumerate(START) for l, (N, k) in enumerate(OWN) for j, m in enumerate(MU)] + [dict(rule='Adam', start='random', pilots=4096, passes=e, step=r, ber=A[i, 0], small_signal=A[i, 1]) for i, (e, r) in enumerate(AD)]).to_csv(HERE / 'amount_own_tuning.csv', index=False, float_format='%.6g')
        PICK = [((h, N, k), MU[T[i, l, :, 0].argmin()]) for i, h in enumerate(START) for l, (N, k) in enumerate(OWN)]; APICK = AD[A[:, 0].argmin()]; print(PICK, APICK, flush=True)
        with Pool(4) as p: E = np.array(p.map(own_test, range(200), chunksize=1), float)
        n = len(own_data(31700000)[2]) - 5 - 20016; wb = g.multinomial(200, np.full(200, .005), 10000) / 200; ci = lambda x: np.quantile(wb @ x, [.025, .975])
        names = [(f'online rule, {N} pilots, {k} passes', h, m) for (h, N, k), m in PICK] + [(f'Adam, 4096 pilots, {APICK[0]} epochs', 'random', APICK[1]), ('Adam, 65536 pilots, 30 epochs', 'random', .003)] + [(f'least squares, {N} pilots', '-', 0) for N in (4096, 65536, 1048576)]
        for i, (a, h, m) in enumerate(names): rows.append(row(a, h, m, E[:, i], n, ci))
    d = pd.DataFrame(rows); d.to_csv(HERE / f'amount_{mode}.csv', index=False, float_format='%.6g'); print(d.to_string())
