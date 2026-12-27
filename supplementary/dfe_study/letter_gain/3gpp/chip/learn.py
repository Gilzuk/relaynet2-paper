"""How fast and at what cost the selector learns: NB-IoT, one copy; network of 16 units against the linear rule, for a budget of labelled blocks (5/6 for training, 1/6 for the thresholds) and a number of training steps. Same recipe as rx_test.py otherwise, main price only; measured on new blocks (rx.py, seeds 899001 to 899003, 20,000 per channel). Descriptive, nothing in the receiver was chosen from it.
python learn.py run H SEED F OUT; python learn.py collect OUT -> learn.csv"""
import sys; A_ = sys.argv[1:]; sys.argv = ['x']; import time, json, glob, rx_sel as R, selector, numpy as np, pandas as pd, torch; from rx import HD, split
torch.set_num_threads(1); LO = -2 ** 31; CH = ('EPA', 'ETU', 'robot0'); STEPS, BUDGET = (30, 100, 300, 1000, 3000, 10000), (360, 1200, 3600, 12000, 36000, 120000, 360000); C = {h: pd.read_csv(HD / f"rx_parts-O3_{'network' if h else 'linear'}.csv").cycles.to_numpy() for h in (0, 16)}
L = lambda f: split(np.load(f)['o'])
if A_[0] == 'run':
    h, seed, F, O = int(A_[1]), int(A_[2]), A_[3], A_[4]; cat = lambda D: {k: np.concatenate([d[k] for d in D]) for k in D[0]}; D = cat([L(f'{F}/big{i}_{c}.npz') for i in range(4) for c in CH]); th = cat([L(f'{F}/thr_{c}.npz') for c in CH]); te = [L(f'{O}/ev_{c}.npz') for c in ('EPA', 'ETU', 'robot1')]; g = np.random.default_rng(seed + 7); p, pt = g.permutation(len(D['ok'])), g.permutation(len(th['ok'])); run0 = R.run; cnt = [0]
    def counted(*a): cnt[0] += 1; return run0(*a)
    for b in BUDGET:
        for s in STEPS:
            R.fit = lambda x, y, hh, q: selector.fit(x, y, hh, q, s); t0 = time.time()
            try: o = R.train({k: a[p[:b * 5 // 6]] for k, a in D.items()}, h, seed); t1 = time.time(); u = {k: a[pt[:b // 6]] for k, a in th.items()}; cnt[0] = 0; R.run = counted; t = R.curve(R.scores(o, u), u['ok'], C[h], (60e6,))[0]; R.run = run0
            except AssertionError: R.run = run0; print('overflow of the integer network', h, seed, b, s, flush=True); continue
            q = []
            for d in te: r = R.run(R.scores(o, d), d['ok'], t); f = R.run(R.scores(o, d), d['ok'], [LO] * 6); q.append((f[0].mean(), r[0].mean(), R.cycles(f, C[0], 0).mean(), R.cycles(r, C[h], 1).mean()))
            q = np.mean(q, 0); row = dict(units=h, seed=seed, budget=b, steps=s, train_seconds=round(t1 - t0, 2), threshold_runs=cnt[0], lost=q[0] - q[1], saved=1 - q[3] / q[2], Mcycles_full=q[2] / 1e6, Mcycles=q[3] / 1e6); print(json.dumps(row), flush=True); open(f'{O}/{h}_{seed}.jsonl', 'a').write(json.dumps(row) + '\n')
if A_[0] == 'collect': r = pd.DataFrame([json.loads(l) for f in sorted(glob.glob(f'{A_[1]}/*.jsonl')) for l in open(f)]).sort_values(['units', 'seed', 'budget', 'steps']); r.to_csv(HD / 'learn.csv', index=False, float_format='%.6g'); print(len(r)); print(r.groupby(['units', 'budget', 'steps'])[['train_seconds', 'lost', 'saved']].mean().unstack().round(4).to_string())
