"""PROTOCOL.md. python confirm.py WORKDIR 5|20|40|70|echo; python confirm.py WORKDIR collect"""
from pipe import *; import explore4_full as Q4
A_ = sys.argv[2]; torch.set_num_threads(1); st = torch.load(CH / 'cheap.pt'); USE = {'3+12': [0, 1, 2], '12+64': [0, 2, 3]}; C3 = {}
for n in ('linear 12+64', 'linear 3+12', '8 12+64'): h, u = n.split(' '); m = Fuse(0 if h == 'linear' else int(h), USE[u]); m.load_state_dict(st[n]); C3[n] = m.eval()
N24 = Q4.Net(24); N24.load_state_dict(torch.load(ME / 'explore6.pt')['network 24']); N24.eval(); names = ['paper (product)', 'first look'] + list(C3) + ['network 24 (expensive)']
def g(a):
    torch.set_num_threads(1); d, e, fl, X, info, b, _ = hard(a, .009); Xf, _, inf = Q4.looks(a); r = [fe((Xf[:, 0] * Xf[:, 1], inf))[0], e.sum()]
    with torch.no_grad():
        for m in C3.values(): r.append(e.sum() - e[fl].sum() + ((vit(m(torch.tensor(X)).numpy()) != info).any(1).sum() if len(fl) else 0))
        r.append(fe((N24(torch.tensor(Xf)).numpy(), inf))[0])
    return r + [len(fl)]
if A_ != 'collect':
    w = A_ if A_ == 'echo' else int(A_)
    with Pool(4) as p: z = np.array(p.map(g, [(w, 400000 + b, 11 if w == 'echo' else 14) for b in range(900 if w == 'echo' else 3000)], chunksize=8))
    np.savez_compressed(CH / f'confirm_{A_}.npz', bad=z.astype('i2'), names=names + ['doubtful frames'])
else:
    Z = {k: np.load(CH / f'confirm_{k}.npz')['bad'] * 100 / F for k in ('5', '20', '40', '70', 'echo')}; Z['halls pooled'] = np.concatenate([Z[k] for k in ('5', '20', '40', '70')]); rows = []
    for k, z in Z.items():
        D = 358 if k == 'echo' else 22; sh = z[:, -1].mean() / 100; rel = lambda gs: 1 + 2 * sh * sum(n * (D + g_) for g_, n in gs) / D; full = 1 + 2 * sum(D + g_ for g_ in (3, 12, 64)) / D + 900 / (3 * D)
        cost = [1, 1, rel(((12, 2), (64, 2))), rel(((3, 1), (12, 2))), rel(((12, 2), (64, 2))), full]
        for i, n in enumerate(names):
            r = dict(condition=k, receiver=n, trials=len(z), bad_frames_pct=z[:, i].mean(), relative_products=cost[i], doubtful_pct=100 * sh)
            for t, j in (('paper', 0), ('first', 1), ('linear1264', 2), ('net24', 5)): d = z[:, i] - z[:, j]; h = 1.96 * d.std(ddof=1) / len(d) ** .5; r |= {f'minus_{t}': d.mean(), f'{t}_lo': d.mean() - h, f'{t}_hi': d.mean() + h}
            rows.append(r)
    r = pd.DataFrame(rows); r.to_csv(CH / 'confirm.csv', index=False, float_format='%.5g'); print(r.iloc[:, [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11]].round(3).to_string()); h = r[r.condition == 'halls pooled'].set_index('receiver').bad_frames_pct; print('share of the gain kept', (h.iloc[0] - h.iloc[1:5]) / (h.iloc[0] - h.iloc[5])); print(r[r.receiver == '8 12+64'][['condition', 'minus_linear1264', 'linear1264_lo', 'linear1264_hi']].round(3).to_string())
