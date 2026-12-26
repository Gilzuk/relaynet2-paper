"""Ten trainings at the smallest budget; see PROTOCOL.md. -> fair_seeds.csv (seeds 4-10 alone, and all ten), fair_seeds_each.csv"""
import numpy as np, pandas as pd, torch, gru
from gru import HERE
torch.set_num_threads(1); c = np.load(HERE / 'fair_trellis.npz'); SIRS = (4, 6, 8, 10, 12); N = 5000; rows = []; each = []; g = np.random.default_rng(25); wb = g.multinomial(N, np.full(N, 1 / N), 4000) / N; Q = list(range(1, 11)); nets = [gru.load(HERE / f'gru/h10_s{q}.pt') for q in Q]
E = {}
for sir in SIRS: s, z = torch.tensor(c[f's{sir}']).float(), torch.tensor(c[f'z{sir}']).float(); E[sir] = np.stack([np.concatenate([gru.errors(n, z[i:i + 1000], s[i:i + 1000]).numpy() for i in range(0, N, 1000)]) for n in nets], 1).astype(float)
for name, idx in (('seeds 4-10', range(3, 10)), ('all ten', range(10))):
    k = len(idx); wr = g.multinomial(k, np.full(k, 1 / k), 4000) / k
    for sir in SIRS:
        for i, (m, f) in enumerate((('ber', lambda x: x / 64), ('packets0', lambda x: (x == 0) * 1.), ('packets3', lambda x: (x <= 3) * 1.))):
            a, b = f(E[sir][:, list(idx)]), f(c[f'e{sir}'][:, i].astype(float)); A, B = ((wb @ a) * wr).sum(1), wb @ b; d = A / B - 1 if m == 'ber' else A - B; lo, hi = np.quantile(d, [.025, .975]); sg = -1 if m == 'ber' else 1; x = a.mean(0)
            rows.append(dict(networks=name, sir=sir, measure=m, network=a.mean(), worst=x.max() if m == 'ber' else x.min(), best=x.min() if m == 'ber' else x.max(), trellis=b.mean(), difference=a.mean() / b.mean() - 1 if m == 'ber' else a.mean() - b.mean(), lo=lo, hi=hi, winner='network' if min(sg * lo, sg * hi) > 1e-9 else 'trellis' if max(sg * lo, sg * hi) < -1e-9 else 'not resolved'))
            if name == 'all ten': each += [dict(seed=q, sir=sir, measure=m, value=v) for q, v in zip(Q, x)]
d = pd.DataFrame(rows); d.to_csv(HERE / 'fair_seeds.csv', index=False, float_format='%.6g'); pd.DataFrame(each).to_csv(HERE / 'fair_seeds_each.csv', index=False, float_format='%.6g'); print(d.round(4).to_string()); print(d.groupby(['networks', 'winner']).size())
