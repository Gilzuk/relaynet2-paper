"""Descriptive sweeps, one quantity at a time from aligned cells with known noise; mean of the four test channels. python sweep.py run nb|rc CHANNEL N FOLDER; python sweep.py collect FOLDER -> sweep.csv"""
import sys; AV = sys.argv[1:]; from gen import *; from decide import data, out, LO, NQ, best_path, simple; import pickle, glob, pandas as pd
P = [('offset, corrected', 'us', v, dict(tau=v), 1, 0, 0) for v in (0, 1, 2, 3, 4, 6)] + [('offset, not corrected', 'us', v, dict(tau=v), 0, 0, 0) for v in (.25, .5, 1, 2, 4)] + [('offset, corrected', 'Hz', v, dict(nu=v), 1, 0, 0) for v in (200, 400, 700)] + [('offset, not corrected', 'Hz', v, dict(nu=v), 0, 0, 0) for v in (50, 100, 200, 400)] \
  + [('measured with error', 'us', v, dict(tau=(-4, 4)), 1, v, 0) for v in (.5, 1, 1.5, 2)] + [('measured with error', 'Hz', v, dict(nu=(-200, 200)), 1, 0, v) for v in (50, 100, 150, 200)] + [('own oscillator', 'Hz', v, dict(mu=v), 1, 0, 0) for v in (30, 60, 100)] + [('noise level told', 'dB', v, dict(noise=v), 1, 0, 0) for v in (3, 6)] + [('cells not aligned at all', 'us', 71, dict(tau=(0, 71.4)), 1, 0, 0)]
if AV[0] == 'run':
    torch.set_num_threads(1); w, ch, n, F = AV[1], AV[2], int(AV[3]), AV[4]; f = lib(w); sel = [pickle.load(open(f'{F}/sel_{w}_16_{q}.pkl', 'rb')) for q in range(3)]; from decide import mod; R = []; B = 500
    for j, (what, unit, v, k, on, et, en) in enumerate(P):
        O = []
        for i in range(n // B): sd = 1300000000 + i + 1000 * (hash_ := sum(map(ord, ch))); s = make[w](ch, B, sd, **k)[0]; r = np.random.default_rng(sd + 500); O.append(go(w, s, f, on * s['tau'] + et * r.choice([-1, 1], B), on * s['nu'] + en * r.choice([-1, 1], B)))
        d = data(w, np.concatenate(O)); a = out(w, d, [np.zeros_like(x) for x in best_path(w, d)], [LO] * NQ[w], 0); N = [out(w, d, mod[w].scores(o, d), o['T'][o['main']], 1, 16) for o in sel]
        R.append(dict(receiver=w, channel=ch, what=what, unit=unit, value=v, n=len(a[0]), simple=simple(w, d)[0].mean(), full=a[0].mean(), network=np.mean([q[0].mean() for q in N]), M_full=a[1].mean() / 1e6, M_network=np.mean([q[1].mean() for q in N]) / 1e6))
    pd.DataFrame(R).to_csv(f'{F}/sweep_{w}_{ch}.csv', index=False); print(w, ch, 'done', flush=True)
else:
    D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{AV[1]}/sweep_*.csv'))]); g = D.groupby(['receiver', 'what', 'unit', 'value'], sort=False)[['n', 'simple', 'full', 'network', 'M_full', 'M_network']].agg(dict(n='sum', simple='mean', full='mean', network='mean', M_full='mean', M_network='mean')).reset_index(); g['saved'] = 1 - g.M_network / g.M_full; g.to_csv(HM / 'sweep.csv', index=False, float_format='%.5g'); print(g.round(3).to_string())
