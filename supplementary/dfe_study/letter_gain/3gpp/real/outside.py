"""Fourth part of PROTOCOL.md: frozen networks outside the main setting. python outside.py FOLDER PACKETS -> outside.csv (files PACKETS/CONDITION_w_CHANNEL.npz of gen_more.py); python outside.py tail FOLDER GLOB -> tail.csv, 95th percentile of the cycles in the main test"""
import sys; A = sys.argv[1:]; from test import *; from points import *; import crc
def policies(w, ch, F, o):
    a, _, false = crc.views(w, o); bad = false.any(1); d = data(w, a); z = lambda r: np.stack([r[0] & ~bad, r[1]], 1).astype(float); N = [pickle.load(open(f'{F}/sel_{w}_16_{q}.pkl', 'rb')) for q in range(3)]; ln = pickle.load(open(f'{F}/sel_{w}_0_0.pkl', 'rb')); R = pickle.load(open(f'{F}/abl_{w}.pkl', 'rb')); s = mod[w].scores(ln, d)
    return dict(full=z(out(w, d, [np.zeros_like(v) for v in best_path(w, d)], [LO] * NQ[w], 0))[:, None], simple=z(simple(w, d))[:, None], perfect=z(perfect(w, d))[:, None], network=np.stack([z(out(w, d, mod[w].scores(q, d), q['T'][q['main']], 1, 16)) for q in N], 1), linear=np.stack([z(out(w, d, s, t, 1, 0)) for t in R['rule', 'linear', 0, None]], 1)), WIDE[w].index(PRICE[w])
CH = dict(rc=('TDL-A30', 'TDL-B100', 'TDL-C300', 'robot1'), nb=('EPA', 'ETU', 'EVA', 'robot1'))
if A[0] != 'tail':
    F, P = A; R = []
    for c in ('p10', 'p05', 'p01', 'third', 'strong'):
        for w in CH:
            for ch in CH[w]:
                f = np.load(f'{P}/{c}_{w}_{ch}.npz'); X, i = policies(w, ch, F, f['o']); n = len(f['o']); g = np.random.default_rng(44); W = g.multinomial(n, np.full(n, 1 / n), 1000).astype(np.float32) / n; fb, nb_ = (W @ X[k].mean(1).astype(np.float32) for k in ('full', 'network')); m = {k: v.mean(0) for k, v in X.items()}; e = m['network'].mean(0); h = hull(*np.r_[m['linear'], m['full']].T)
                R.append(dict(condition=c, receiver=w, channel=ch, n=n, identity=f['hit'].mean(), lost_full=1 - m['full'][0, 0], lost_simple=1 - m['simple'][0, 0], lost=m['full'][0, 0] - e[0], lost_lo=np.quantile(fb[:, 0] - nb_[:, 0], .025), lost_hi=np.quantile(fb[:, 0] - nb_[:, 0], .975), M_simple=m['simple'][0, 1] / 1e6, M_full=m['full'][0, 1] / 1e6, M_network=e[1] / 1e6, saved=1 - e[1] / m['full'][0, 1], saved_lo=np.quantile(1 - nb_[:, 1] / fb[:, 1], .025), saved_hi=np.quantile(1 - nb_[:, 1] / fb[:, 1], .975), saved_perfect=1 - m['perfect'][0, 1] / m['full'][0, 1], linear_lost=m['full'][0, 0] - m['linear'][i, 0], linear_saved=1 - m['linear'][i, 1] / m['full'][0, 1], fewer_than_linear=1 - e[1] / np.interp(e[0], *h), linear_covered=bool(h[0].min() <= e[0] <= h[0].max())))
    r = pd.DataFrame(R); r.to_csv(HM / 'outside.csv', index=False, float_format='%.5g'); g = r.groupby(['condition', 'receiver'], sort=False).mean(numeric_only=True); pd.set_option('display.width', 250); print(g.round(4).T.to_string()); print('U1', bool((g.lost <= .005).all() and (r.saved_lo > 0).all()), 'smallest', r.saved_lo.min(), 'largest loss', r.lost.max())
else:
    F, G = A[1:]; R = []
    for w in CH:
        for ch in CH[w]:
            o = np.concatenate([np.load(f)['o'] for f in sorted(glob.glob(G.format(w=w, c=ch)))]); X, _ = policies(w, ch, F, o); q = lambda k: [f(X[k][:, j, 1]) for j in range(X[k].shape[1]) for f in [lambda v: np.quantile(v, .95) / 1e6]]; R.append(dict(receiver=w, channel=ch, full=np.mean(q('full')), network=np.mean(q('network')), simple=np.mean(q('simple'))))
    r = pd.DataFrame(R); r.to_csv(HM / 'tail.csv', index=False, float_format='%.5g'); print(r.to_string())
