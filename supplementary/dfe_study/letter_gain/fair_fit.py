"""fair_more.py with the cell values of the classical receiver fitted at each point; see PROTOCOL.md. python fair_fit.py run [frames] -> fair_fit.npz; python fair_fit.py report -> fair_fit.csv"""
import sys; AV = sys.argv[1:]; sys.argv[1:] = ['x']
import fair_more as M; from fair_more import *
PTS = [i for i, p in enumerate(POINTS) if p[0] != 'interference' and p[2] != 'strong']; PIL = 113000000
def task(a):
    b, sir, B, cf, w = a; s, z = frame2(b, SNR, sir, B); kn = s.copy(); kn[13:] = 0; return s, z, [np.sum(t[13:77] * t[12:76] != s[13:77] * s[12:76]) for c, l in cf for t in [search(z, kn, w, l, np.random.default_rng(b), *c)]]
if __name__ == '__main__':
    t0 = time.time(); C = [(c, l) for c in configs(BUD) for l in PRI]
    if AV[0] == 'run':
        N = int(AV[1]) if len(AV) > 1 else 5000; old = np.load(HERE / 'fair_more.npz'); M.AMP.update({A: level(A) for A in (.6, .8, 1., 1.2, 1.6, LIN_A)}); out = {}
        for i in PTS:
            part, A, kind, sir = POINTS[i]; M.COND = (A, kind)
            def many(n, B, cf, w):
                with Pool(4) as p: return p.map(task, [(b, sir, B, cf, w) for b in range(n)], chunksize=10)
            r = many(256, PIL, [], None); X = np.concatenate([cells(a[0].astype(float), 2, 82, *TC) for a in r]); Y = np.concatenate([a[1][2:] for a in r]); w = np.linalg.solve(X.T @ X + 1e-3 * np.eye(8), X.T @ Y)
            e = np.array([a[2] for a in many(min(N, 1000), TU, C, w)]).astype(float); best = [C[int(np.argmin(f(e).mean(0) * (1 if m == 'ber' else -1)))] for m, f in MEAS]; r = many(N, TE, best, w)
            assert all((r[b][0] == old[f's{i}'][b]).all() and np.allclose(r[b][1], old[f'z{i}'][b], atol=1e-6) for b in range(0, N, 7)); out[f'e{i}'] = np.array([a[2] for a in r], np.uint8); print(part, A, kind, sir, best, round(time.time() - t0), flush=True)
        np.savez_compressed(HERE / 'fair_fit.npz', **out)
    else:
        import torch, gru; torch.set_num_threads(4)
        c, o = np.load(HERE / 'fair_more.npz'), np.load(HERE / 'fair_fit.npz'); N = len(o[f'e{PTS[0]}']); g = np.random.default_rng(35); wb = g.multinomial(N, np.full(N, 1 / N), 4000) / N; wr = g.multinomial(10, np.full(10, .1), 4000) / 10; rows = []; nets = [gru.load(HERE / f'gru/h10_s{q}.pt') for q in range(1, 11)]
        for i in PTS:
            part, A, kind, sir = POINTS[i]; s, z = (torch.tensor(c[f'{k}{i}'][:N], dtype=torch.float32) for k in 'sz'); n = np.stack([np.concatenate([gru.errors(net, z[j:j + 1000], s[j:j + 1000]).numpy() for j in range(0, N, 1000)]) for net in nets], 1).astype(float)
            for name, idx in (('three', range(3)), ('ten', range(10))):
                W = wr if name == 'ten' else g.multinomial(3, np.full(3, 1 / 3), 4000) / 3
                for j, (m, f) in enumerate(MEAS):
                    a, b, old = f(n[:, list(idx)]), f(o[f'e{i}'][:, j].astype(float)), f(c[f'{m}{i}'][:N].astype(float)); X, Y = ((wb @ a) * W).sum(1), wb @ b; d = X / Y - 1 if m == 'ber' else X - Y; lo, hi = np.quantile(d, [.025, .975]); sg = -1 if m == 'ber' else 1
                    rows.append(dict(networks=name, part=part, A=A, kind=kind, sir=sir, measure=m, network=a.mean(), fitted=b.mean(), not_fitted=old.mean(), difference=a.mean() / b.mean() - 1 if m == 'ber' else a.mean() - b.mean(), lo=lo, hi=hi, winner='network' if min(sg * lo, sg * hi) > 1e-9 else 'classical' if max(sg * lo, sg * hi) < -1e-9 else 'not resolved'))
        d = pd.DataFrame(rows); d.to_csv(HERE / 'fair_fit.csv', index=False, float_format='%.6g'); e = d[d.networks == 'three']; print(e.drop(columns='networks').round(4).to_string()); print(d.groupby(['networks', 'part', 'A', 'kind', 'winner']).size().unstack(fill_value=0))
