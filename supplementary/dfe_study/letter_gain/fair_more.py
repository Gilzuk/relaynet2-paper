"""Smallest budget: amplifier saturation, interference and capacity, other channels; see PROTOCOL.md, part "Saturation, capacity and other channels".
python fair_more.py run [frames] -> fair_more_tuning.csv, fair_more.npz; python fair_more.py report -> fair_more.csv, fair_more_capacity.csv
python fair_more.py report wide -> the same for the networks of gru_wide.py: fair_more_wide.csv, fair_more_wide_capacity.csv"""
import sys; MY = sys.argv[1:]; sys.argv[1:] = ['x']
import fair_snr as FS; from fair_snr import *
SNR, TU, TE = 20, 108000000, 109000000; LIN_A = 1e6; J = 'joint, tuned search'
AMP = {}                                                # output level for each saturation level, relative to A = 1.2
def tapset(g, kind): r = {'mild': ((0, .3), (0, .2)), 'strong': ((.7, 1.), (.5, .9))}.get(kind, ((.3, .7), (.2, .5))); q = np.r_[1., g.uniform(*r[0]), g.uniform(*r[1])]; return q / np.linalg.norm(q)
rapp = lambda u, A: u / np.sqrt(1 + (u / A) ** 2)
def level(A):
    g = np.random.default_rng(1); p = lambda a: np.sqrt(np.mean([np.mean(rapp(u, a) ** 2) for u in U])); U = [lfilter(tapset(g, ''), [1.], g.choice([-1., 1.], 200)) for _ in range(2000)]; return p(1.2) / p(A)
def link2(g, n, snr, sir, k):
    """explore3.link with saturation level A, kind of channel, and number of interferers from COND; the signal power after the amplifier is the same for every A"""
    A, kind = COND; m = 2 if kind == 'two interferers' else 1; s = g.choice([-1., 1.], n); y = AMP[A] * rapp(lfilter(tapset(g, kind), [1.], s), A) * np.exp(1j * g.uniform(0, 2 * np.pi)) + np.sqrt(.5 * 10 ** (-snr / 10)) * (g.normal(size=n) + 1j * g.normal(size=n))
    for _ in range(m): y = y + 10 ** (-sir / 20) / np.sqrt(m) * np.exp(1j * g.uniform(0, 2 * np.pi)) * lfilter(tapset(g, kind), [1.], g.choice([-1., 1.], n))
    return s, y, None
def frame2(b, snr, sir, B): s, y, _ = link2(np.random.default_rng(B + 1000000 + b), 300, snr, sir, 1); s = s[:T_]; z = rot(y[:T_]); return s, (z if z[:13, 0] @ s[:13] >= 0 else -z)
POINTS = [('saturation', A, '', sir) for A in (.6, .8, 1., 1.6, LIN_A) for sir in (4, 8)] + [('interference', 1.2, '', sir) for sir in (0, 2, 4, 6, 8, 10, 12, 16, 20, 99)] + [('channel', 1.2, k, 8) for k in ('mild', 'strong', 'two interferers')]
if __name__ == '__main__':
    t0 = time.time(); WIDE = MY[1:] == ['wide']; N = int(MY[1]) if len(MY) > 1 and not WIDE else 5000; NT = min(N, 1000)
    if MY[0] == 'run':
        AMP.update({A: level(A) for A in (.6, .8, 1., 1.2, 1.6, LIN_A)}); print('levels', {k: round(v, 3) for k, v in AMP.items()}, flush=True)
        fair.W0 = prior(); G.B0 = 97000000; G.LIN = G.fit6((0, 0)); G.NET = {}; G.PAY = (64,); G.CONF = True; G.link = link2; FS.frame = frame2; out = {}; rows = []; cf = [(c, l) for c in configs(BUD) for l in PRI]
        for i, (part, A, kind, sir) in enumerate(POINTS):
            COND = (A, kind); G.B0 = TU; G.PICK = {(SNR, sir, 64): ALL}
            with Pool(4) as p: D = pd.DataFrame([r[2] for r in p.map(one, [(b, SNR, sir, cf) for b in range(NT)], chunksize=5)])
            best = {}
            for m, f in MEAS:
                v = f(D).mean() * (1 if m == 'ber' else -1); best[m] = v.idxmin()
                for r in dict.fromkeys(k[0] for k in D): k = v[[k for k in D if k[0] == r]].idxmin(); rows.append(dict(point=i, part=part, A=A, kind=kind, sir=sir, measure=m, receiver=r, setting=str(k[1]), tuning=abs(v[k]), chosen=k == best[m]))
            G.B0 = TE; pk = {}
            for k in set(best.values()):
                if k[0] != J: pk.setdefault(k[0], set()).add(k[1])
            G.PICK = {(SNR, sir, 64): pk} if pk else {}
            with Pool(4) as p: r = p.map(one, [(b, SNR, sir, [k[1] for k in set(best.values()) if k[0] == J]) for b in range(N)], chunksize=20)
            out[f's{i}'] = np.stack([a[0] for a in r]).astype(np.int8); out[f'z{i}'] = np.stack([a[1] for a in r]).astype(np.float32)
            for m, k in best.items(): out[f'{m}{i}'] = np.array([a[2][k] for a in r], np.uint8)
            print(part, A, kind, sir, {m: k[0] for m, k in best.items()}, round(time.time() - t0), flush=True)
        pd.DataFrame(rows).to_csv(HERE / 'fair_more_tuning.csv', index=False, float_format='%.6g'); np.savez_compressed(HERE / 'fair_more.npz', **out)
    else:
        import torch, gru
        c = np.load(HERE / 'fair_more.npz'); t = pd.read_csv(HERE / 'fair_more_tuning.csv'); N = len(c['s0']); g = np.random.default_rng(24); wb = g.multinomial(N, np.full(N, 1 / N), 4000) / N; wr = g.multinomial(3, np.full(3, 1 / 3), 4000) / 3; nets = [gru.load(HERE / (f'gru_wide/h10_s{q + 10}.pt' if WIDE else f'gru/h10_s{q}.pt')) for q in (1, 2, 3)]; rows = []; pk = {}; W = '_wide' if WIDE else ''
        for i, (part, A, kind, sir) in enumerate(POINTS):
            s, z = (torch.tensor(c[f'{k}{i}'], dtype=torch.float32) for k in 'sz'); n = np.stack([np.concatenate([gru.errors(net, z[j:j + 1000], s[j:j + 1000]).cpu().numpy() for j in range(0, N, 1000)]) for net in nets], 1).astype(float)
            for m, f in MEAS:
                a, b = f(n), f(c[f'{m}{i}'].astype(float)); X, Y = ((wb @ a) * wr).sum(1), wb @ b; pk[part, sir, m] = (a.mean(), X, b.mean(), Y); d = X / np.maximum(Y, 1e-9) - 1 if m == 'ber' else X - Y; lo, hi = np.quantile(d, [.025, .975]); sg = -1 if m == 'ber' else 1
                rows.append(dict(part=part, A=A, kind=kind, sir=sir, measure=m, against=t[(t.point == i) & (t.measure == m) & t.chosen].receiver.iloc[0], network=a.mean(), classical=b.mean(), difference=a.mean() / max(b.mean(), 1e-9) - 1 if m == 'ber' else a.mean() - b.mean(), lo=lo, hi=hi, winner='network' if min(sg * lo, sg * hi) > 1e-9 else 'classical' if max(sg * lo, sg * hi) < -1e-9 else 'not resolved'))
        d = pd.DataFrame(rows); d.to_csv(HERE / f'fair_more{W}.csv', index=False, float_format='%.6g'); print(d.round(4).to_string()); print(d.groupby(['part', 'A', 'kind', 'winner']).size().unstack(fill_value=0)); rows = []
        for m in ('packets0', 'packets3'):
            r = pk['interference', 99, m]; ref = r[1] if r[0] > r[2] else r[3]; r0 = max(r[0], r[2]); perm = g.permutation(4000)
            for sir in [p[3] for p in POINTS if p[0] == 'interference' and p[3] < 99]:
                for who, j in (('network', 0), ('classical', 2)): v = pk['interference', sir, m]; q = 2 * v[j + 1] / ref[perm]; rows.append(dict(measure=m, sir=sir, receiver=who, turns=r0, sharing=2 * v[j], gain=2 * v[j] / r0, lo=np.quantile(q, .025), hi=np.quantile(q, .975)))
        d = pd.DataFrame(rows); d.to_csv(HERE / f'fair_more{W}_capacity.csv', index=False, float_format='%.6g'); print(d.round(3).to_string())
