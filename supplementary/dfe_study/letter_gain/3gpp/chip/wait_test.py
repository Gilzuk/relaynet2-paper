"""NB-IoT with one extra cycle per instruction fetch: parts measured again on the CV32E40P, applied to the blocks and thresholds of rx_test.py (nothing chosen again). python wait_test.py parts linear|network F -> F/wait_K.txt; python wait_test.py test F -> wait.csv"""
import sys, pickle; ARG = sys.argv[1:]; sys.argv = ['x']; import subprocess as sp_; _run = sp_.run; sp_.run = lambda a, **k: _run(['+iwait=1' if v == '+iwait=0' else v for v in a] if isinstance(a, list) else a, **k)
from full import *; import rx_sel as R, pandas as pd; F = ARG[-1]; LO = -2 ** 31; CH = ('EPA', 'ETU', 'robot0'); load = lambda f: split(np.load(f)['o']); torch.set_num_threads(1)
if ARG[0] == 'parts':
    k = ARG[1]; o = pickle.load(open(f"{F}/sel_{'16_0' if k == 'network' else '0_0'}.pkl", 'rb')); p = [signals(c, 8, 896000000 + i) for i, c in enumerate(CH)]; B, P = full('-O3', o, [LO] * 6, {q: np.concatenate([x[q] for x in p]) for q in 'YKNRC'}, True, k + '_wait'); np.savetxt(f'{F}/wait_{k}.txt', P); print(k, P.round())
else:
    rows = []
    for ch in ('EPA', 'ETU', 'robot1'):
        d = load(f'{F}/te_{ch}.npz')
        for w in (0, 1):
            C = {k: np.loadtxt(f'{F}/wait_{k}.txt') if w else pd.read_csv(HD / f'rx_parts-O3_{k}.csv').cycles.to_numpy() for k in ('linear', 'network')}; f = lambda q, t, s, k: (lambda r: (r[0].mean(), R.cycles(r, C[k], s).mean() / 1e6))(R.run(R.scores(q, d), d['ok'], t or q['T'][3])); L = pickle.load(open(f'{F}/sel_0_0.pkl', 'rb')); a = f(L, [LO] * 6, 0, 'linear'); b = f(L, None, 1, 'linear'); n = np.mean([f(pickle.load(open(f'{F}/sel_16_{q}.pkl', 'rb')), None, 1, 'network') for q in range(3)], 0)
            rows.append(dict(channel=ch, wait=w, Mcycles_full=a[1], Mcycles_linear=b[1], Mcycles_network=n[1], saved_linear=1 - b[1] / a[1], saved_network=1 - n[1] / a[1], one_attempt_with_decoding=C['linear'][[3, 5, 6, 7]].sum() / 1e6))
    pd.DataFrame(rows).to_csv(HD / 'wait.csv', index=False, float_format='%.5g'); print(pd.DataFrame(rows).round(3).to_string())
