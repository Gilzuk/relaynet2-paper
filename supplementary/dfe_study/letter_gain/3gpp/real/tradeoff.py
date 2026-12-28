"""Work against lost packets for every price of a lost packet, on the test packets of confirm_sync.py; descriptive. python tradeoff.py nb|rc CHANNEL FOLDER -> FOLDER/sy/trade_*.csv; python tradeoff.py collect FOLDER -> tradeoff.csv (mean of the four channels)"""
import sys; A = sys.argv[1:]; from test import *
if A[0] != 'collect':
    w, ch, F = A; d = data(w, np.concatenate([np.load(f)['o'] for f in sorted(glob.glob(f'{F}/sy/te*_{w}_{ch}.npz'))])); X = everyone(w, d, F); f, m = X['full'].mean((0, 1)); R = []
    for k in ('linear', 'one', 'decoder'): R += [dict(rule=k, price=MU[w][i] / 1e6, correct=c, cycles=y) for i, (c, y) in enumerate(X[k].mean(0))]
    N = np.mean([[out(w, d, s, o['T'][i], 1, 16)[0:2] for i in range(len(MU[w]))] for o in [pickle.load(open(f'{F}/sel_{w}_16_{q}.pkl', 'rb')) for q in range(3)] for s in [mod[w].scores(o, d)]], axis=(0, 3)); R += [dict(rule='network', price=p / 1e6, correct=c, cycles=y) for p, (c, y) in zip(MU[w], N)]
    R.append(dict(rule='perfect', price=0, **dict(zip(('correct', 'cycles'), X['perfect'].mean((0, 1)))))); t = pd.DataFrame(R); t['lost'] = f - t.correct; t['work'] = t.cycles / m; t.insert(0, 'channel', ch); t.insert(0, 'receiver', w); t['n'] = len(X['full']); t.to_csv(f'{F}/sy/trade_{w}_{ch}.csv', index=False); print(w, ch, 'done', flush=True)
else:
    t = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{A[1]}/sy/trade_*.csv'))]); g = t.groupby(['receiver', 'rule', 'price']).agg(channels=('channel', 'size'), n=('n', 'sum'), lost=('lost', 'mean'), work=('work', 'mean')).reset_index(); assert (g.channels == 4).all(); g.to_csv(HM / 'tradeoff.csv', index=False, float_format='%.5g'); print(g.to_string())
