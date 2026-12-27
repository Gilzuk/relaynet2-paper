"""Descriptive part of the second part of PROTOCOL.md: full receiver with offsets measured from 8, 16 or 32 bursts, and from 16 bursts with new fading in every burst; the same packets for all. python sync_sweep.py nb|rc CHANNEL SEED N OUT.csv; python sync_sweep.py collect FOLDER -> sync_sweep.csv"""
from gen_sync import *; import pandas as pd, glob
if __name__ == '__main__':
    if AV[0] == 'collect': pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{AV[1]}/sw_*.csv'))]).to_csv(HM / 'sync_sweep.csv', index=False, float_format='%.5g'); sys.exit()
    torch.set_num_threads(1); w, ch, seed, n, out = AV[:5]; f = lib(w); R = []; ok = lambda o: (lambda d: decide.out(w, d, [np.zeros_like(v) for v in decide.best_path(w, d)], [decide.LO] * decide.NQ[w], 0)[0].mean())(decide.data(w, o)); import decide
    for name, o in (('8 bursts', dict(bursts=8)), ('16 bursts', {}), ('32 bursts', dict(bursts=32)), ('16 bursts, new fading in each', dict(fresh=True))):
        D = [run(w, ch, int(seed) * 1000 + i, 500, f, **o) for i in range(int(n) // 500)]; g = lambda k: np.concatenate([d[k] for d in D]); R.append(dict(receiver=w, channel=ch, measurement=name, n=int(n), identity=g('hit').mean(), etau_median=np.median(abs(g('etau'))), enu_median=np.median(abs(g('enu'))), full=ok(g('o')), full_true=ok(g('true')))); print(R[-1], flush=True)
    pd.DataFrame(R).to_csv(out, index=False)
