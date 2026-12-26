"""Two short-packet links sharing a channel against taking turns; see PROTOCOL.md. -> share_tuning.csv, share.csv"""
import sys; sys.argv[1:] = ['dev']
import explore6 as G
from explore6 import *
RANGE = [2, 22]
def data(seed, frames=8000, n=150):
    g = np.random.default_rng(seed); X, Y, Z, C, U = [], [], [], [], []; b = n - 5; lo, hi = (90, 100) if seed == G.B0 + 77 else RANGE
    for _ in range(frames):
        s, y, _ = link(g, n, g.uniform(14, 26), g.uniform(lo, hi), 1); z = rot(y); z = z if z[:, 0] @ s >= 0 else -z; X.append(feats2(z, s, A0, b, F)); Y.append(s[A0:b]); Z.append(z[A0:b]); C.append(cells(s, A0, b, *TC)); U.append(win(z[:, 1], A0, b))
    return np.ascontiguousarray(np.concatenate(X)), np.concatenate(Y), np.concatenate(Z), np.concatenate(C), np.concatenate(U)
G.data = data; G.PAY = (64,); G.B0 = 97000000; SIR = (4, 6, 8, 10, 12, 16, 20)
if __name__ == '__main__':
    t0 = time.time(); J = [(r, 32) for r in range(5)] + [(0, 0), (77, 0)]
    with Pool(4) as p: f = dict(zip(J, p.map(G.fit6, J, chunksize=1)))
    lin, clean = f.pop((0, 0)), f.pop((77, 0)); nets = f; tune = []; rows = []; print('fits', time.time() - t0, flush=True); g = np.random.default_rng(19); wb = g.multinomial(3000, np.full(3000, 1 / 3000), 4000) / 3000; wr = g.multinomial(5, np.full(5, .2), 4000) / 5; ref = {}
    ok = lambda x, t: (np.rint(np.asarray(x) * 64) <= t).astype(float); ci = lambda x: np.quantile(x, [.025, .975])
    for sir in (99,) + SIR:
        G.LIN = clean if sir == 99 else lin; G.CONF = False; G.NET = {}
        with Pool(4) as p: d = pd.DataFrame(p.map(test6, [((20, sir), b) for b in range(600)], chunksize=5))
        pick = {}; best = {}
        for t in (0, 3):
            for r in dict.fromkeys(k[1] for k in d): m, k = max((ok(d[k], t).mean(), -d[k].mean(), k[2]) for k in d if k[1] == r)[::2]; best[t, r] = k; pick.setdefault(r, set()).add(k)
            tune += [dict(sir=sir, corrects=t, receiver=k[1], setting=str(k[2]), correct=ok(d[k], t).mean()) for k in d]
        G.PICK = {(20, sir, 64): pick}; G.CONF = True; G.NET = {} if sir == 99 else nets
        with Pool(4) as p: D = pd.DataFrame(p.map(test6, [((20, sir), b) for b in range(100000, 103000)], chunksize=10))
        for t in (0, 3):
            cl = {r: ok(D[64, r, k], t) for (u, r), k in best.items() if u == t}
            if sir == 99:
                r = max((r for r in cl if '8 x 8' not in r), key=lambda r: np.mean(ok(d[64, r, best[t, r]], t))); ref[t] = wb @ cl[r]; rows.append(dict(sir='turns', corrects=t, receiver=r, per_slot=cl[r].mean(), lo=ci(ref[t])[0], hi=ci(ref[t])[1])); continue
            q = np.stack([ok(D[k], t) for k in D if k[1].startswith('network')], 1); bn = 2 * ((wb @ q) * wr).sum(1)
            for r, x in [('network 32, frozen', q)] + list(cl.items()):
                b = bn if x is q else 2 * (wb @ x); v = b - g.permutation(ref[t]); w = bn - b; rows.append(dict(sir=sir, corrects=t, receiver=r, per_slot=2 * x.mean(), lo=ci(b)[0], hi=ci(b)[1], minus_turns=2 * x.mean() - rows[t // 3]['per_slot'], turns_lo=ci(v)[0], turns_hi=ci(v)[1], network_minus=2 * (q.mean() - x.mean()), net_lo=ci(w)[0], net_hi=ci(w)[1]))
        print(sir, time.time() - t0, flush=True)
    pd.DataFrame(tune).to_csv(HERE / 'share_tuning.csv', index=False, float_format='%.6g'); d = pd.DataFrame(rows); d.to_csv(HERE / 'share.csv', index=False, float_format='%.6g')
    for t in (0, 3): e = d[d.corrects == t]; print(f'corrects {t}: turns', e.iloc[0].receiver, round(e.iloc[0].per_slot, 3)); print(e[e.sir != 'turns'].pivot_table(index='receiver', columns='sir', values='per_slot', sort=False).round(3).to_string())
    print(d[d.sir != 'turns'].drop(columns=['lo', 'hi']).round(3).to_string())
