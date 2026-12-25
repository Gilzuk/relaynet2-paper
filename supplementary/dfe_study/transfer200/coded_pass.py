"""Paired block resampling of the 90% block criterion for gradual Echo64 (companion of coded_margin.py).

Reads codedgrid_slow.npz; writes coded_pass.csv. Exploratory; added in review.
"""
import csv
import numpy as np
a = np.load('codedgrid_slow.npz')
n = a['snrs']
p = (a['counts'][:, :, :, 1] <= 7.6).astype(float)  # BER <= 1e-3 on 7600 bits
w = np.random.default_rng(71203).multinomial(200, np.full(200, 1 / 200), 10000)
r = np.einsum('ab,sbk->ask', w, p) / 200
first = lambda x: np.min(np.where(x >= .9 - 1e-12, n[None, :, None], np.inf), axis=1)
obs, res = first(p.mean(1)[None])[0], first(r)
assert np.isfinite(res).all()
i = list(n).index(12)
with open('coded_pass.csv', 'w', newline='') as f:
    out = csv.writer(f, lineterminator='\n')
    out.writerow('chain first_dB_90pct delta_dB p025_delta p975_delta fraction_above_baseline pass_at_12 '
                 'pass_diff_points p025_points p975_points only_dfe_passes only_chain_passes'.split())
    for j, chain in enumerate(a['chains']):
        d = res[:, j] - res[:, 0]
        q = 100 * (r[:, i, j] - r[:, i, 0])
        x, y = p[i, :, 0], p[i, :, j]
        out.writerow([chain, obs[j], obs[j] - obs[0], *np.quantile(d, [.025, .975]), (d > 0).mean(), int(y.sum()),
                      round(100 * (y - x).mean(), 3), *np.round(np.quantile(q, [.025, .975]), 3),
                      int((x > y).sum()), int((y > x).sum())])
