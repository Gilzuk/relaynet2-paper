"""Amendment 2 of PROTOCOL.md. Usage: python tuned_hall.py WORKDIR -> tuned_hall.csv"""
from common import *
MU = (.05, .1, .2, .3, .4, .6, .8); RX = (('DFE22', 22, 'dfe', 1), ('DFE46', 46, 'dfe', 1), ('NN22', 22, 'tanh', 2), ('NN94', 46, 'tanh', 2), ('NN12u22', 22, 'tanh', 12))
go = lambda ids, rxs: (run(hall_trial, [(b, 120, 60, 70, rxs) for b in ids])[:, :, :F] == 0).mean(2) * 100
tune = go(range(10000, 11000), [(*r[1:], 'archive', m) for r in RX for m in MU]).mean(0).reshape(len(RX), -1); mu = [MU[i] for i in tune.argmax(1)]
q = go(range(13000, 15000), [(*r[1:], 'archive', m) for r, m in zip(RX, mu)]); rows = []
for j, r in enumerate(RX):
    d = q[:, j] - q[:, 0]; lo, hi = boot(d, [5, j])
    rows.append(dict(receiver=r[0], mu=mu[j], correct_pct=q[:, j].mean(), minus_dfe22=d.mean(), lo=lo, hi=hi, tuning=' '.join(f'{v:.3f}' for v in tune[j])))
pd.DataFrame(rows).to_csv(HERE / 'tuned_hall.csv', index=False, float_format='%.6g'); print(pd.DataFrame(rows).to_string())
