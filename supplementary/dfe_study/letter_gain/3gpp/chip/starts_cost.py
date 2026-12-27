"""How much do the savings of the letter depend on the 24 blocks on which an attempt was measured (1.02 million cycles; 1.07 on 72 blocks)? Selectors of the letter, unchanged, on the test blocks of starts_test.py, letter's starts. python starts_cost.py F -> starts_cost.csv"""
import sys; B_ = sys.argv[1:]; sys.argv = ['x']; from starts_rx import *; F = B_[0]; G = json.load(open(HD.parent / 'gpu/selectors.json'))['nb']; G = [{k: v if k == 'H' else np.array(v, np.int64) for k, v in s.items()} for s in G[:3]]; rows = []
C = {'24 blocks (letter)': {k: pd.read_csv(HD / f'rx_parts-O3_{k}.csv').cycles.to_numpy() for k in ('network', 'linear')}, '72 blocks': {k: parts(False, '-O3', k) for k in ('network', 'linear')}}
for ch in ('EPA', 'ETU', 'robot1'):
    d = load(F, 'old', ['te'], [ch]); fu = R.run(R.scores(G[0], d), d['ok'], [LO] * 6); rs = [R.run(R.scores(o, d), d['ok'], o['T']) for o in G]
    for n, c in C.items(): a = R.cycles(fu, c['linear'], 0).mean(); b = np.mean([R.cycles(r, c['network'], 1).mean() for r in rs]); rows.append(dict(channel=ch, measured_on=n, Mcycles_full=a / 1e6, Mcycles_network=b / 1e6, saved=1 - b / a))
r = pd.DataFrame(rows); r.to_csv(HD / 'starts_cost.csv', index=False, float_format='%.5g'); print(r.round(4).to_string())
