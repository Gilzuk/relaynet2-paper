"""Small network first, large trellis search only for packets that fail; see PROTOCOL.md, part "Two receivers in one device".
python pair.py run SIR [frames] -> pair_SIR.npz; python pair.py report -> pair.csv"""
import sys; AV = sys.argv[1:]; sys.argv[1:] = ['x']
import fair; from fair import *
NEW = 118000000; HI = 6976
def best(w, sir): t = pd.read_csv(HERE / 'fair_tuning.csv'); e = t[(t.budget == w) & (t.sir == sir)]; i = e.packets0.idxmax(); return eval(e.search[i]), e.prior[i]
def one(a):
    b, sir, cf = a; s, z = make(b, sir, NEW); kn = s.copy(); kn[13:] = 0; r = []
    for j, (c, lam) in enumerate(cf): t = search(z, kn, fair.W0, lam, np.random.default_rng([b, j]), *c); r.append(np.sum(t[13:77] * t[12:76] != s[13:77] * s[12:76]))
    return s, z, r
if __name__ == '__main__':
    if AV[0] == 'run':
        fair.W0 = prior(); sir = int(AV[1]); N = int(AV[2]) if len(AV) > 2 else 5000; t0 = time.time(); cf = [best(860, sir), best(HI, sir)]
        with Pool(4) as p: r = p.map(one, [(b, sir, cf) for b in range(N)], chunksize=20)
        np.savez_compressed(HERE / f'pair_{sir}.npz', s=np.array([a[0] for a in r]).astype(np.int8), z=np.array([a[1] for a in r]).astype(np.float32), e=np.array([a[2] for a in r]).astype(np.uint8)); print(sir, cf, N, 'frames', round(time.time() - t0), 's', flush=True)
    else:
        import torch, gru; torch.set_num_threads(4); nets = [gru.load(HERE / f'gru/h10_s{q}.pt') for q in range(1, 11)]; g = np.random.default_rng(36); rows = []
        for sir in SIRS:
            c = np.load(HERE / f'pair_{sir}.npz'); s, z = (torch.tensor(c[k], dtype=torch.float32) for k in 'sz'); lo_, hi_ = c['e'].T.astype(int); N = len(hi_); E, U = [], []
            for n in nets:
                E.append(gru.errors(n, z, s).numpy())
                with torch.no_grad(): U.append(torch.nn.functional.softplus(-n(z, s)[:, 13:77].abs()).sum(1).numpy())
            E, U = np.stack(E, 1), np.stack(U, 1); H = hi_[:, None]; full = lambda f: 860 + HI * f
            R = {'network alone': (E, np.full(E.shape, 860.)), 'pair': (np.where(E > 0, H, E), full(E > 0)), 'pair, no check': (np.where(U > .1, H, E), full(U > .1)), 'trellis 6976': (H, np.full(H.shape, float(HI))), 'classical pair': (np.where(lo_ > 0, hi_, lo_)[:, None], full(lo_ > 0)[:, None])}
            wb = g.multinomial(N, np.full(N, 1 / N), 2000) / N; wr = g.multinomial(10, np.full(10, .1), 2000) / 10; m = lambda x: ((wb @ x) * wr).sum(1) if x.shape[1] == 10 else (wb @ x)[:, 0]; ok = lambda k: (R[k][0] == 0) * 1.
            for k, (e, cost_) in R.items():
                r = dict(sir=sir, receiver=k, packets0=ok(k).mean(), ber=e.mean() / 64, mults=cost_.mean())
                for o, nm in (('trellis 6976', 'alone'), ('classical pair', 'classical_pair')): d = m(ok(k)) - m(ok(o)); q = m(e * 1.) / m(R[o][0] * 1.) - 1; r |= {f'd_{nm}': ok(k).mean() - ok(o).mean(), f'lo_{nm}': np.quantile(d, .025), f'hi_{nm}': np.quantile(d, .975), f'ber_{nm}': e.mean() / R[o][0].mean() - 1, f'ber_lo_{nm}': np.quantile(q, .025), f'ber_hi_{nm}': np.quantile(q, .975)}
                rows.append(r)
        d = pd.DataFrame(rows); d.to_csv(HERE / 'pair.csv', index=False, float_format='%.6g'); print(d.round(4).to_string())
