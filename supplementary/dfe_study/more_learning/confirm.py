"""PROTOCOL.md. python confirm.py WORKDIR 5|20|40|70|echo -> confirm_*.npz; python confirm.py WORKDIR collect -> confirm.csv"""
import explore6 as Q; from explore6 import *; import stage2; stage2.MU[40] = .1
A_ = sys.argv[2]; st = torch.load(ME / 'explore6.pt'); f0, f24 = Net(0), Net(24); f0.load_state_dict(st['linear fusion']); f24.load_state_dict(st['network 24'])
Q.RULES |= {'linear fusion': f0.eval(), 'network 24': f24.eval()}; names = list(Q.RULES); torch.set_num_threads(1)
if A_ != 'collect':
    w = A_ if A_ == 'echo' else int(A_)
    with Pool(int(os.environ.get('J', 4))) as p: z = np.array(p.map(test, [(w, 300000 + b, 11 if w == 'echo' else 14) for b in range(900 if w == 'echo' else 3000)], chunksize=8))
    np.savez_compressed(ME / f'confirm_{A_}.npz', bad=z.astype('i2'), rules=names)
else:
    Z = {k: np.load(ME / f'confirm_{k}.npz')['bad'] * 100 / F for k in ('5', '20', '40', '70', 'echo')}; Z['halls pooled'] = np.concatenate([Z[k] for k in ('5', '20', '40', '70')]); rows = []
    for k, z in Z.items():
        for i, n in enumerate(names): d = z[:, -1] - z[:, i]; h = 1.96 * d.std(ddof=1) / len(d) ** .5; rows.append(dict(condition=k, rule=n, trials=len(z), bad_frames_pct=z[:, i].mean(), network_minus_rule=d.mean(), lo=d.mean() - h, hi=d.mean() + h))
    r = pd.DataFrame(rows); r.to_csv(ME / 'confirm.csv', index=False, float_format='%.5g'); print(r.round(3).to_string())
