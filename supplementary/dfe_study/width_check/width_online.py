"""Part B of PROTOCOL.md. Usage: python width_online.py WORKDIR echo|5|20|70 -> width_online_*.csv"""
from common import *
what = sys.argv[2]; echo = what == 'echo'; D = 358 if echo else 22
base = [('dfe', 1, '-')] + [('tanh', H, s) for H in (2, 4, 8, 12) for s in ('archive', 'random')]
def go(ids, rxs):
    return run(echo_trial, [(b, 12, rxs) for b in ids]) if echo else run(hall_trial, [(b, 120, 60, int(what), rxs) for b in ids])
def good(z): return -z[:, :, 0] / 7600 if echo else (z[:, :, :F] == 0).mean(2) * 100
tune = good(go(range(200, 400) if echo else range(10000, 11000), [(D, *r, m) for r in base for m in MUS])).mean(0).reshape(len(base), len(MUS))
mu = [MUS[i] for i in tune.argmax(1)]
z = go(range(400, 800) if echo else range(11000, 13000), [(D, *r, m) for r, m in zip(base, mu)]); q = good(z); rows = []
for j, (k, H, s) in enumerate(base):
    lo, hi = boot(q[:, j] - q[:, 0], [2, j]); sg = -1 if echo else 1
    rows.append(dict(condition='Echo64 12 dB' if echo else f'120x60 {what} Hz 14 dB', receiver=k, units=H, start=s, mu=mu[j], trials=len(z),
        metric='dest BER' if echo else 'correct relay frames %', value=sg * q[:, j].mean(), minus_dfe=sg * (q[:, j] - q[:, 0]).mean(),
        lo=min(sg * lo, sg * hi), hi=max(sg * lo, sg * hi), disagree_fraction_relay=z[:, j, 1 if echo else F].mean() / (404 * F),
        tuning=' '.join(f'{sg * v:.6g}' for v in tune[j]))); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(HERE / f'width_online_{what}.csv', index=False, float_format='%.6g')
