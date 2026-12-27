"""Part A of PROTOCOL.md. Usage: python offline.py WORKDIR -> offline.csv"""
from base import *
SET = [(H, 10) for H in (1, 2, 4, 8, 12)] + [(12, n) for n in (5, 15, 20)]
Wt = {H: weights(H) for H in (1, 2, 4, 8, 12)}
def fit(job):
    H, n, r = job; W, v = Wt[H][0][r], Wt[H][1][r]
    D = np.concatenate([go(*TR[n][b], W, v, ns=2000)[1] for b in range(20)]); X, d = D[:, :13], D[:, 13]
    w = np.linalg.lstsq(X, d, rcond=None)[0]; lam = 1e-6 * len(d)
    f = lambda w: np.logaddexp(0, -d * (X @ w)).sum() + lam / 2 * w @ w
    for _ in range(100):
        p = 1 / (1 + np.exp(np.clip(d * (X @ w), -500, 500))); g = -X.T @ (d * p) + lam * w
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + lam * np.eye(13), g); t = 1.; f0 = f(w)
        while f(w - t * step) > f0 and t > 1e-6: t /= 2
        w = w - t * step
        if t * abs(step).max() < 1e-8 * abs(w).max(): break
    return w
def test(job):
    b, n = job; s, z = block(31100000 + b, n); o = []
    for i, (H, m) in enumerate(SET):
        if m == n: o.append([np.r_[go(s, z, Wt[H][0][r], Wt[H][1][r], B=C[i][r]), go(s, z, C[i][r][None], one, 2)[0], go(s, z, LS[r][None], one, 2)[0]] for r in range(200)])
    return o
def check(b):
    s, z = block(25100000 + b, 10); return [[go(s, z, Wt[H][0][r], Wt[H][1][r])[0] for r in range(200)] for H in Wt]
if __name__ == '__main__':
    from archive import read
    old = np.stack([np.load(f'width_13_{H}.npz')['10'][:, :10, 0] for H in (1, 2, 4, 8)] + [read(10)[0][:, :10, 2]])
    with Pool(4) as p: new = np.array(p.map(check, range(10))).transpose(1, 2, 0)
    print('cells differing from the archive, by width, of 2000:', (new != old).sum((1, 2)), 'max', abs(new - old.astype(int)).max(), flush=True)
    TR = {n: [block(31000000 + b, n) for b in range(20)] for n in (10, 5, 15, 20)}
    with Pool(4) as p: C = np.array(p.map(fit, [(H, n, r) for H, n in SET for r in range(200)], chunksize=5)).reshape(len(SET), 200, 13)
    with Pool(4) as p: R = [np.array(p.map(test, [(b, n) for b in range(200)], chunksize=2), float) for n in (10, 5, 15, 20)]
    e = np.concatenate(R, 1)                               # block, setting, run, value
    g = np.random.default_rng(11); wb = g.multinomial(200, np.full(200, .005), 10000) / 200; wr = g.multinomial(200, np.full(200, .005), 10000) / 200; rows = []
    ci = lambda x: np.quantile(((wb @ x) * wr).sum(1), [.025, .975])
    for i, (H, n) in enumerate(SET):
        x = e[:, i]; N = x[0, 0, 1]; small, near = x[..., 2] / N, x[..., 3] / N; d = (x[..., 0] - x[..., 5]) / N; l = (x[..., 0] - x[..., 6]) / N
        rows.append(dict(units=H, snr=n, symbols=int(x[..., 1].sum()), small_signal=small.mean(), closest=near.mean(), closest_lo=ci(near)[0], closest_hi=ci(near)[1],
            closest_min_run=near.mean(0).min(), net_right_when_differs=x[..., 4].sum() / max(x[..., 3].sum(), 1), ber=x[..., 0].mean() / N, ber_closest=x[..., 5].mean() / N, ber_ls=x[..., 6].mean() / N,
            net_minus_closest=d.mean(), d_lo=ci(d)[0], d_hi=ci(d)[1], net_minus_ls=l.mean(), l_lo=ci(l)[0], l_hi=ci(l)[1])); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(HERE / 'offline.csv', index=False, float_format='%.6g')
