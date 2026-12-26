"""online_part*.csv, online_frames.npz -> online_network.csv, online.csv (network after training against the classical receiver with the same known packets)"""
import numpy as np, pandas as pd, torch, gru, online_test as O
from pathlib import Path
torch.set_num_threads(4); H = O.HERE; c = np.load(H / 'online_frames.npz'); p = pd.concat([pd.read_csv(f) for f in sorted(H.glob('online_part?.csv'))]).sort_values(['sir', 'start', 'pilots', 'seed', 'set', 'when']); p.to_csv(H / 'online_network.csv', index=False, float_format='%.6g')
print(p.groupby(['sir', 'start', 'pilots', 'when'])[['ber', 'packets0', 'packets3', 'step', 'seconds']].mean().round(4).to_string()); g = np.random.default_rng(32); N = 5000; wb = g.multinomial(N, np.full(N, 1 / N), 4000) / N; w3 = lambda: g.multinomial(3, np.full(3, 1 / 3), 4000) / 3; rows = []
for sir in O.SIRS:
    k = f'strong{sir}'
    for n in O.NS:
        E = []
        for q in (1, 2, 3):
            for j in range(3): a = gru.Net(10); a.load_state_dict(torch.load(H / f'online_nets/{k}_n{n}_s{q}_p{j}.pt', weights_only=True)); E.append(O.err(a.eval(), c[f's_{k}'], c[f'z_{k}']))
        E = np.stack(E, 1).astype(float); C = c[f'e_{k}_{n}'].astype(float)            # networks: 3 trainings x 3 sets of packets; classical: 3 sets
        for i, (m, f) in enumerate((('ber', lambda x: x / 64), ('packets0', lambda x: (x == 0) * 1.), ('packets3', lambda x: (x <= 3) * 1.))):
            a, b = f(E), f(C[:, :, i]); ws, wq = w3(), w3(); A = np.einsum('bi,bi->b', wb @ a, np.einsum('bq,bj->bqj', wq, ws).reshape(4000, 9)); B = ((wb @ b) * ws).sum(1); d = A / B - 1 if m == 'ber' else A - B; lo, hi = np.quantile(d, [.025, .975]); sg = -1 if m == 'ber' else 1
            rows.append(dict(sir=sir, pilots=n, measure=m, network=a.mean(), classical=b.mean(), difference=a.mean() / b.mean() - 1 if m == 'ber' else a.mean() - b.mean(), lo=lo, hi=hi, winner='network' if min(sg * lo, sg * hi) > 1e-9 else 'classical' if max(sg * lo, sg * hi) < -1e-9 else 'not resolved'))
d = pd.DataFrame(rows); d.to_csv(H / 'online.csv', index=False, float_format='%.6g'); print(d.round(4).to_string())
