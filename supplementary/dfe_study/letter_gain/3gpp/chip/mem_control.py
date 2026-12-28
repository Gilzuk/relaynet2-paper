"""What is it in the memory that helps? Same test blocks as mem_test.py, full search from memory (all thresholds open), order changed. Added after the test because the gain did not fade at 480 ms.
own: as in the test; shuffled: every block of a device replaced in time, so the memory is of the same device but of a random other moment; other: the memory comes from another device (blocks of all devices interleaved).
python mem_control.py CASE F OUT; python mem_control.py collect OUT -> mem_control.csv"""
import sys; B_ = sys.argv[1:]; import json, numpy as np
if B_[0] == 'collect':
    import pandas as pd; r = pd.DataFrame([json.load(open(f'{B_[1]}/ctl{i}.json')) for i in range(9)]); r.loc[9] = ['all', *r.iloc[:, 1:].mean()]; from mem import HD; r.to_csv(HD / 'mem_control.csv', index=False, float_format='%.5g'); print(r.round(4).to_string()); sys.exit()
sys.argv = ['x', 'none', B_[1]]; from mem_test import *; i = int(B_[0]); k, fd, ms = CASES[i]; m = 500; s = sequences(k, m, 957000001 + i, fd, ms); f = looplib(f'ctl{i}', pickle.load(open(f'{B_[1]}/train_0_0.pkl', 'rb')), [LO] * 6); I = np.arange(m * T).reshape(m, T); g = np.random.default_rng(i); r = dict(case='%s%d, %d ms' % CASES[i])
for nm, J, mem in (('none', I, 0), ('own', I, 1), ('shuffled', g.permuted(I, axis=1), 1), ('other', np.stack([I[(np.arange(m) + 7 * t) % m, t] for t in range(T)], 1), 1)): J = J.ravel(); o = loop({q: v[J] for q, v in s.items()}, f, mem); r[nm] = o[:, 0].mean(); r[nm + '_attempts'] = o[:, 3].mean()
json.dump(r, open(f'{B_[2]}/ctl{i}.json', 'w')); print(r, flush=True)
