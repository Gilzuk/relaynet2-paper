"""Networks trained offline for the strong-echo channel against the classical receiver fitted there; see PROTOCOL.md, part "Trained for the site". -> site.csv"""
import numpy as np, pandas as pd, torch, gru, online_test as O
torch.set_num_threads(4); H = O.HERE; c = np.load(H / 'online_frames.npz'); N = 5000; g = np.random.default_rng(34); wb = g.multinomial(N, np.full(N, 1 / N), 4000) / N; w3 = lambda: g.multinomial(3, np.full(3, 1 / 3), 4000) / 3; rows = []; nets = [gru.load(H / f'gru_site/h10_s{q}.pt') for q in (21, 22, 23)]
for sir in O.SIRS:
    k = f'strong{sir}'; E = np.stack([O.err(n, c[f's_{k}'], c[f'z_{k}']) for n in nets], 1).astype(float); C = c[f'e_{k}_1024'].astype(float)
    for i, (m, f) in enumerate((('ber', lambda x: x / 64), ('packets0', lambda x: (x == 0) * 1.), ('packets3', lambda x: (x <= 3) * 1.))):
        a, b = f(E), f(C[:, :, i]); A, B = ((wb @ a) * w3()).sum(1), ((wb @ b) * w3()).sum(1); d = A / B - 1 if m == 'ber' else A - B; lo, hi = np.quantile(d, [.025, .975]); sg = -1 if m == 'ber' else 1
        rows.append(dict(sir=sir, measure=m, network=a.mean(), worst=a.mean(0).max() if m == 'ber' else a.mean(0).min(), best=a.mean(0).min() if m == 'ber' else a.mean(0).max(), classical=b.mean(), difference=a.mean() / b.mean() - 1 if m == 'ber' else a.mean() - b.mean(), lo=lo, hi=hi, winner='network' if min(sg * lo, sg * hi) > 1e-9 else 'classical' if max(sg * lo, sg * hi) < -1e-9 else 'not resolved'))
d = pd.DataFrame(rows); d.to_csv(H / 'site.csv', index=False, float_format='%.6g'); print(d.round(4).to_string())
