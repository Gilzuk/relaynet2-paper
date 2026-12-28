"""Tests of the recurrent receiver; see PROTOCOL.md. Usage: python gru_eval.py TAG FILE.pt [FILE.pt ...] -> gru_{TAG}_share.csv, gru_{TAG}_sweep.csv"""
import sys; ARG = sys.argv[1:]; sys.argv[1:] = ['dev']
import share, explore6 as G
from explore6 import *
SIRS = (4, 6, 8, 10, 12, 16); N1 = 3000; HEAVY = 'joint, whole frame, 8 x 8'
def frame(a): b, snr, sir, B0 = a; s, y, _ = link(np.random.default_rng(B0 + 1000000 + b), 300, snr, sir, 1); s = s[:82]; z = rot(y[:82]); return s, (z if z[:13, 0] @ s[:13] >= 0 else -z)
def detect(files, jobs):
    """error counts, frames x networks; frames are made before PyTorch starts its threads"""
    with Pool(4) as p: q = p.map(frame, jobs, chunksize=200)
    import torch, gru
    s, z = (torch.tensor(np.stack([a[i] for a in q]), dtype=torch.float32) for i in (0, 1))
    return np.stack([np.concatenate([gru.errors(n, z[i:i + 1000].to(gru.DEV), s[i:i + 1000].to(gru.DEV)).cpu().numpy() for i in range(0, len(s), 1000)]) for n in map(gru.load, files)], 1)
if __name__ == '__main__':
    tag, files = ARG[0], ARG[1:]; g = np.random.default_rng(21); k = len(files); ci = lambda x: np.quantile(x, [.025, .975]); cache = HERE / 'gru_classical.npz'; names = []; t0 = time.time()
    if not cache.exists():
        G.B0 = 97000000; G.LIN = G.fit6((0, 0)); G.B0 = 101000000; G.CONF = True; G.NET = {}; t = pd.read_csv(HERE / 'share_tuning.csv', dtype={'sir': str}); out = {}
        for sir in SIRS:
            e = t[(t.sir == str(sir)) & ~t.receiver.str.startswith('network')]; best = {(c, r): eval(x.setting) for (c, r), h in e.groupby(['corrects', 'receiver']) for x in [h.loc[h.correct.idxmax()]]}; pick = {}
            for (c, r), v in best.items(): pick.setdefault(r, set()).add(v)
            G.PICK = {(20, sir, 64): pick}
            with Pool(4) as p: D = pd.DataFrame(p.map(test6, [((20, sir), b) for b in range(N1)], chunksize=10))
            for (c, r), v in best.items(): out[f'{sir}|{c}|{r}'] = np.rint(D[64, r, v].to_numpy() * 64).astype(np.uint8)
            print('classical', sir, round(time.time() - t0), flush=True)
        np.savez_compressed(cache, **out)
    C = np.load(cache); wb = g.multinomial(N1, np.full(N1, 1 / N1), 4000) / N1; wr = g.multinomial(k, np.full(k, 1 / k), 4000) / k; rows = []; E = detect(files, [(b, 20, s, 101000000) for s in SIRS for b in range(N1)]).reshape(len(SIRS), N1, k)
    for i, s in enumerate(SIRS):
        for c in (0, 3):
            x = (E[i] <= c).astype(float); bn = 2 * ((wb @ x) * wr).sum(1); rows.append(dict(sir=s, corrects=c, receiver='network', per_slot=2 * x.mean(), lo=ci(bn)[0], hi=ci(bn)[1], ber=E[i].mean() / 64))
            for f in C.files:
                a, b, r = f.split('|')
                if int(a) == s and int(b) == c: y = (C[f] <= c).astype(float); d = bn - 2 * (wb @ y); rows.append(dict(sir=s, corrects=c, receiver=r, per_slot=2 * y.mean(), ber=C[f].mean() / 64, network_minus=2 * (x.mean() - y.mean()), net_lo=ci(d)[0], net_hi=ci(d)[1]))
    d = pd.DataFrame(rows); d.to_csv(HERE / f'gru_{tag}_share.csv', index=False, float_format='%.6g')
    for c in (0, 3): print('corrects', c); print(d[d.corrects == c].pivot_table(index='receiver', columns='sir', values='per_slot', sort=False).round(3).to_string())
    ok = True
    for (s, c), e in d.groupby(['sir', 'corrects']):
        q = e[~e.receiver.isin(['network', HEAVY])]; b = q.loc[q.per_slot.idxmax()]; h = e[e.receiver == HEAVY].iloc[0]; ok &= s > 10 or bool((q.net_lo > 0).all()); print(f'SIR {s}, corrects {c}: against best ({b.receiver}) {b.network_minus:+.3f} [{b.net_lo:+.3f}, {b.net_hi:+.3f}], against 65 passes {h.network_minus:+.3f} [{h.net_lo:+.3f}, {h.net_hi:+.3f}]')
    print('TEST 1 PASSED' if ok else 'TEST 1 NOT PASSED', round(time.time() - t0), flush=True); rows = []
    for s in range(0, 21, 2):
        m = np.load(HERE / f'mc/part0_snr{s}.npz'); R = m['receivers']; Z = m['errors'] / 64; N = len(Z); e = detect(files, [(b, s, 8, 98000000) for b in range(N)]) / 64; cols = {'network': e, 'old network': Z[:, R == 'network 32, frozen'], **{r: Z[:, R == r] for r in R if not r.startswith('network')}}; bt = {r: np.empty(1000) for r in cols}
        for i in range(1000):
            w = np.bincount(g.integers(N, size=N), minlength=N) / N
            for r, x in cols.items(): v = w @ x; bt[r][i] = v[g.integers(len(v), size=len(v))].mean()
        for r, x in cols.items(): rows.append(dict(snr=s, receiver=r, ber=x.mean(), lo=ci(bt[r])[0], hi=ci(bt[r])[1], network_relative=e.mean() / x.mean() - 1, rel_lo=ci(bt['network'] / bt[r] - 1)[0], rel_hi=ci(bt['network'] / bt[r] - 1)[1]))
    d = pd.DataFrame(rows); d.to_csv(HERE / f'gru_{tag}_sweep.csv', index=False, float_format='%.6g'); print(d.pivot_table(index='receiver', columns='snr', values='ber', sort=False).round(4).to_string()); print(d[d.receiver != 'network'].pivot_table(index='receiver', columns='snr', values='network_relative', sort=False).round(2).to_string()); print(round(time.time() - t0))
