"""Smallest budget at other SNRs; see PROTOCOL.md, part "Smallest budget at other SNRs". Usage: python fair_snr.py run [frames] -> fair_snr_tuning.csv, fair_snr.npz; python fair_snr.py report -> fair_snr.csv"""
import sys; ARGS = sys.argv[1:]; sys.argv[1:] = ['x']
import fair; from fair import *; ARG = ARGS
SNRS = (8, 12, 16, 24); SIR3 = (4, 8, 12); BUD = 860; B_TUNE, B_TEST = 106000000, 107000000; SIMPLE = ('linear DFE', 'trellis', 'joint, whole frame, 1 x 4'); PRI = (3., 30., 300.); MEAS = (('ber', lambda e: e / 64), ('packets0', lambda e: (e == 0) * 1.), ('packets3', lambda e: (e <= 3) * 1.))
def frame(b, snr, sir, B): s, y, _ = link(np.random.default_rng(B + 1000000 + b), 300, snr, sir, 1); s = s[:T_]; z = rot(y[:T_]); return s, (z if z[:13, 0] @ s[:13] >= 0 else -z)
def one(a):
    """errors of the searches cf and of the simple receivers (settings in G.PICK) on one frame"""
    b, snr, sir, cf = a; s, z = frame(b, snr, sir, G.B0); kn = s.copy(); kn[13:] = 0; o = {}
    for c, lam in cf: t = search(z, kn, fair.W0, lam, np.random.default_rng(b), *c); o['joint, tuned search', (c, lam)] = np.sum(t[13:77] * t[12:76] != s[13:77] * s[12:76])
    if (snr, sir, 64) in G.PICK: o.update({k[1:]: round(v * 64) for k, v in test6(((snr, sir), b)).items()})
    return s, z, o
ALL = {'linear DFE': [(v, l, i) for v in ('i', 'iq') for l in (30., 300., 3000.) for i in range(3)], 'trellis': [(q, l, p, i) for q in (0, 1) for l in (3., 30., 300., 3000.) for p in AR for i in range(3)], SIMPLE[2]: [(3.,), (30.,)]}
if __name__ == '__main__':
    t0 = time.time()
    if ARG[0] == 'run':
        N, NT = (int(ARG[1]),) * 2 if len(ARG) > 1 else (5000, 1000); fair.W0 = prior(); G.B0 = 97000000; G.LIN = G.fit6((0, 0)); G.NET = {}; G.PAY = (64,); G.CONF = True; out = {}; rows = []; cf = [(c, l) for c in configs(BUD) for l in PRI]
        for snr in SNRS:
            for sir in SIR3:
                G.B0 = B_TUNE; G.PICK = {(snr, sir, 64): ALL}
                with Pool(4) as p: D = pd.DataFrame([r[2] for r in p.map(one, [(b, snr, sir, cf) for b in range(NT)], chunksize=5)])
                best = {}
                for m, f in MEAS:
                    v = f(D).mean() * (1 if m == 'ber' else -1); best[m] = v.idxmin()
                    for r in dict.fromkeys(k[0] for k in D): k = v[[k for k in D if k[0] == r]].idxmin(); rows.append(dict(snr=snr, sir=sir, measure=m, receiver=r, setting=str(k[1]), tuning=abs(v[k]), chosen=k == best[m]))
                G.B0 = B_TEST; J = 'joint, tuned search'; pk = {}
                for k in set(best.values()):
                    if k[0] != J: pk.setdefault(k[0], set()).add(k[1])
                G.PICK = {(snr, sir, 64): pk} if pk else {}
                with Pool(4) as p: r = p.map(one, [(b, snr, sir, [k[1] for k in set(best.values()) if k[0] == J]) for b in range(N)], chunksize=20)
                out[f's{snr}_{sir}'] = np.stack([a[0] for a in r]).astype(np.int8); out[f'z{snr}_{sir}'] = np.stack([a[1] for a in r]).astype(np.float32)
                for m, k in best.items(): out[f'{m}{snr}_{sir}'] = np.array([a[2][k] for a in r], np.uint8)
                print(snr, sir, {m: k[0] for m, k in best.items()}, round(time.time() - t0), flush=True)
        pd.DataFrame(rows).to_csv(HERE / 'fair_snr_tuning.csv', index=False, float_format='%.6g'); np.savez_compressed(HERE / 'fair_snr.npz', **out)
    else:
        import torch, gru
        c = np.load(HERE / 'fair_snr.npz'); t = pd.read_csv(HERE / 'fair_snr_tuning.csv'); N = len(c['s8_4']); g = np.random.default_rng(23); wb = g.multinomial(N, np.full(N, 1 / N), 4000) / N; wr = g.multinomial(3, np.full(3, 1 / 3), 4000) / 3; nets = [gru.load(HERE / f'gru/h10_s{q}.pt') for q in (1, 2, 3)]; rows = []
        for snr in SNRS:
            for sir in SIR3:
                s, z = (torch.tensor(c[f'{k}{snr}_{sir}'], dtype=torch.float32) for k in 'sz'); n = np.stack([np.concatenate([gru.errors(net, z[i:i + 1000], s[i:i + 1000]).cpu().numpy() for i in range(0, N, 1000)]) for net in nets], 1).astype(float)
                for m, f in MEAS:
                    a, b = f(n), f(c[f'{m}{snr}_{sir}'].astype(float)); A, B = ((wb @ a) * wr).sum(1), wb @ b; d = A / np.maximum(B, 1e-9) - 1 if m == 'ber' else A - B; lo, hi = np.quantile(d, [.025, .975]); sg = -1 if m == 'ber' else 1
                    rows.append(dict(snr=snr, sir=sir, measure=m, against=t[(t.snr == snr) & (t.sir == sir) & (t.measure == m) & t.chosen].receiver.iloc[0], network=a.mean(), classical=b.mean(), difference=a.mean() / b.mean() - 1 if m == 'ber' else a.mean() - b.mean(), lo=lo, hi=hi, winner='network' if min(sg * lo, sg * hi) > 1e-9 else 'classical' if max(sg * lo, sg * hi) < -1e-9 else 'not resolved'))
        d = pd.DataFrame(rows); d.to_csv(HERE / 'fair_snr.csv', index=False, float_format='%.6g'); print(d.round(4).to_string()); print(d.groupby(['snr', 'winner']).size().unstack(fill_value=0))
