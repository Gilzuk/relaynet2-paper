"""Clock cycles per block of the whole receiver, selector included: the blocks and classifiers of peek_test.py with the measured cycles of chip/. python cycles.py TRAINING_FOLDER O3|Os -> cycles_O3.csv. Descriptive: same test blocks as peek_test.py, thresholds chosen again on the training blocks for the measured ratio D.
The selector pays its features, networks and peeks; the features after a joint attempt are charged like those before (not ported yet). The CRC (all receivers) and the choice of random numbers are left out."""
from peek import *; import pandas as pd; from pathlib import Path
HD = Path(__file__).parent; S, O = sys.argv[1:3]; torch.set_num_threads(2); c = pd.read_csv(HD / f'chip/cost_{O}.csv').filter(like='cyc_').mean(); J = pd.read_csv(HD / f'chip/joint_cost_{O}.csv').cycles.mean(); DEC = c.cyc_round1 + c.cyc_rounds23 + c.cyc_trace; D = DEC / J; F, N, P = c.cyc_features, c.cyc_network, c.cyc_peek; print(O, 'joint', round(J), 'decoding', round(DEC), 'ratio', round(D, 3))
load = lambda f: (lambda P: {k: np.concatenate([p[k] for p in P]) for k in P[0]})([np.load(x) for x in f]); tr = load([f'{S}/tr_{k}.npz' for k in ('EPA', 'ETU', 'robot0')]); rows = []
def total(s, ok, t, sel):
    g, w, dec, att = run4(s, ok, t, D); a = np.round(att); return g, c.cyc_simple + J * w + sel * (F + 2 * N + a * (F + 2 * N) + starts_(s, ok, t) * (P + N))
def starts_(s, ok, t):
    p1, pany, pc, pm, pa, q0, qd = s; n, k = pc.shape; f = p1 >= t[0]; good = f & (q0 >= t[5]) & ok[:, 0]; m = f.astype(float); live = ~good & (pany >= t[1])
    for i in range(k): rd = live & (pc[:, i] >= t[2]); m += rd; w = rd & (qd[:, i] >= t[6]) & ok[:, i + 1]; live = live & ~w & (pm[:, i] >= t[3])
    return m
R = {'linear + peek': [rules4(tr, 0)], 'network + peek': [rules4(tr, 16, q) for q in range(3)]}; T = {k: [choose4(scores4(r, tr), tr['ok'], D, .002, (0, 1, 2, 3, 5, 6)) for r in v] for k, v in R.items()}
for ch in ('EPA', 'ETU', 'robot1'):
    d = load([HD / f'peek_test/{ch}.npz']); s0 = scores4(R['linear + peek'][0], d); A = {'no selector': [total(s0, d['ok'], [-1e9] * 7, 0)]} | {k: [total(scores4(r, d), d['ok'], t, 1) for r, t in zip(R[k], T[k])] for k in R}; b = A['no selector'][0][1].mean(); A['simple receiver alone'] = [(d['ok'][:, 0], np.full(len(d['ok']), c.cyc_simple + DEC))]
    for k, v in A.items(): g, m = np.mean([x[0].mean() for x in v]), np.mean([x[1].mean() for x in v]); rows.append(dict(channel=ch, receiver=k, correct=g, cycles=m, against_no_selector=m / b, cycles_per_correct=m / g)); print(ch.ljust(7), k.ljust(22), f'correct {g:.4f}  Mcycles {m/1e6:.3f}  {m/b:.3f}  per correct block {m/g/1e6:.3f}', flush=True)
pd.DataFrame(rows).to_csv(HD / f'cycles_{O}.csv', index=False, float_format='%.6g')
