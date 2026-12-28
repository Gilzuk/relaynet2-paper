"""Robot route; see PROTOCOL.md. python robot_test.py classical SIR [frames per point] -> robot_SIR.npz (test packets, errors of the two searches, chosen settings); python robot_test.py report -> robot.csv"""
import sys; AV = sys.argv[1:]; sys.argv[1:] = ['x']
import fair, robot, torch, gru; from fair import *
FIT, TESTP = np.arange(100), np.arange(100, 200); torch.set_num_threads(1); gen = lambda s: torch.Generator().manual_seed(s); cells8 = lambda s: cells(s, 2, 82, *TC)
def one(a):
    b, s, z, cf, w = a; kn = s.copy(); kn[13:] = 0; r = []
    for j, (c, l) in enumerate(cf): t = search(z, kn, w, l, np.random.default_rng([b, j]), *c); r.append(np.sum(t[13:77] * t[12:76] != s[13:77] * s[12:76]))
    return r
def many(pool, s, z, cf, w): return np.array(pool.map(one, [(i, a.astype(float), np.ascontiguousarray(b.astype(float)), cf, w) for i, (a, b) in enumerate(zip(s, z))], chunksize=10))
def cellfit():
    X = Y = 0
    for r in (4, 8, 12):
        s, z, _ = robot.packets(1000, 20, r, FIT, gen(730000000 + r))
        for a, b in zip(s.numpy().astype(float), z.numpy().astype(float)): x = cells8(a); X = X + x.T @ x; Y = Y + x.T @ b[2:]
    return np.linalg.solve(X + 1e-3 * np.eye(8), Y)
if __name__ == '__main__':
    t0 = time.time()
    if AV[0] == 'classical':
        sir = int(AV[1]); per = int(AV[2]) if len(AV) > 2 else 50; w = cellfit(); g = np.random.default_rng(38); best = []; ok = lambda e: (e == 0).mean(0)
        with Pool(4) as p:
            for bud in (860, 6976):
                C = configs(bud); C = [C[i] for i in sorted(g.permutation(len(C))[:24])]; cf = [(c, l) for c in C for l in (3., 30., 300.)]
                s, z, _ = robot.packets(200, 20, sir, FIT, gen(731000000 + sir)); e = many(p, s.numpy(), z.numpy(), cf, w); cf = [cf[i] for i in np.argsort(-ok(e), kind='stable')[:6]]
                s, z, _ = robot.packets(1000, 20, sir, FIT, gen(732000000 + sir)); e = many(p, s.numpy(), z.numpy(), cf, w); best.append(cf[int(np.argmax(ok(e)))]); print(sir, bud, best[-1], ok(e).round(3), round(time.time() - t0), flush=True)
            own = np.repeat(TESTP, per); s, z, a = robot.packets(len(own), 20, sir, TESTP, gen(733000000 + sir), own=own); e = many(p, s.numpy(), z.numpy(), best, w)
        np.savez_compressed(HERE / f'robot_{sir}.npz', s=s.numpy().astype(np.int8), z=z.numpy(), point=own, e=e.astype(np.uint8), cost=[cost(*c) for c, _ in best], settings=str(best)); print(sir, 'test', ok(e), round(time.time() - t0), 's')
    else:
        g = np.random.default_rng(39); rows = []; sets = {'as published': 'gru/h10_s{}.pt', 'short': 'gru_robot/short_s{}.pt', 'long': 'gru_robot/long_s{}.pt'}; sets = {k: v for k, v in sets.items() if (HERE / v.format(1)).exists()}
        for sir in (4, 8, 12):
            c = np.load(HERE / f'robot_{sir}.npz'); s, z = torch.tensor(c['s'], dtype=torch.float32), torch.tensor(c['z']); P = len(np.unique(c['point'])); l, h = c['e'].astype(int).T; cl, ch = c['cost']; per = len(l) // P; av = lambda x: x.reshape(P, per, -1).mean(1)
            R = {'860 search': (l[:, None], np.full((len(l), 1), cl)), '6976 search': (h[:, None], np.full((len(l), 1), ch)), 'classical pair': (np.where(l > 0, h, l)[:, None], (cl + ch * (l > 0))[:, None])}
            for k, f in sets.items(): E = np.stack([gru.errors(gru.load(HERE / f.format(q)), z, s).numpy() for q in (1, 2, 3)], 1); R['network, ' + k] = (E, np.full(E.shape, 860.)); R['pair, ' + k] = (np.where(E > 0, h[:, None], E), 860 + ch * (E > 0))
            wb = g.multinomial(P, np.full(P, 1 / P), 4000) / P; w3 = g.multinomial(3, np.full(3, 1 / 3), 4000) / 3; m = lambda x: ((wb @ x) * w3).sum(1) if x.shape[1] == 3 else (wb @ x)[:, 0]; ok = {k: av((v[0] == 0) * 1.) for k, v in R.items()}
            for k, (e, cc) in R.items():
                r = dict(sir=sir, receiver=k, packets0=ok[k].mean(), ber=e.mean() / 64, mults=cc.mean(), repeated=(e > 0).mean() if k.startswith('network') else np.nan)
                for o, nm in (('6976 search', 'search'), ('classical pair', 'classical_pair')): d = m(ok[k]) - m(ok[o]); r |= {f'gain_{nm}': ok[k].mean() - ok[o].mean(), f'lo_{nm}': np.quantile(d, .025), f'hi_{nm}': np.quantile(d, .975)}
                rows.append(r)
        d = pd.DataFrame(rows); d.to_csv(HERE / 'robot.csv', index=False, float_format='%.6g'); print(d.round(4).to_string())
