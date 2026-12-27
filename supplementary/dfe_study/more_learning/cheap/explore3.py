"""python explore3.py WORKDIR gen|fit"""
from pipe import *; import time; T0 = time.time(); THR = .015; sys.path.insert(0, '/')
def g(a): return hard(a, THR)
if sys.argv[2] == 'gen':
    for part, base, plan in (('train', 260000, ((5, 1000), (20, 1000), (70, 1000), ('echo', 240))), ('test', 290000, ((5, 700), (20, 700), (40, 700), (70, 700), ('echo', 250)))):
        o = {}
        for w, n in plan:
            sn = 11 if w == 'echo' else 14; r = run(g, [(w, base + b, sn + ((-2, -1, 0)[b % 3] if part == 'train' else 0)) for b in range(n)]) if False else None
            with Pool(4) as pool: r = pool.map(g, [(w, base + b, sn + ((-2, -1, 0)[b % 3] if part == 'train' else 0)) for b in range(n)], chunksize=4)
            o[w] = [np.stack([a[0] for a in r]), np.stack([a[1] for a in r]), np.concatenate([a[2] + F * i for i, a in enumerate(r)])] + [np.concatenate([a[k] for a in r]) for k in (3, 4, 5, 6)]; print(part, w, 'flagged', len(o[w][2]) / o[w][0].size, round(time.time() - T0), flush=True)
        torch.save(o, f'/tmp/claude-0/s/310643518120/scratchpad/cheap_{part}.pt', pickle_protocol=4)
else:
    torch.set_num_threads(4); tr, te = (torch.load(f'/tmp/claude-0/s/310643518120/scratchpad/cheap_{k}.pt', weights_only=False) for k in ('train', 'test')); g_ = np.random.default_rng(1)
    X = torch.tensor(np.concatenate([v[3][g_.permutation(len(v[3]))[:4000]] for v in tr.values()]).reshape(-1, 4 * NL)) if False else torch.tensor(np.concatenate([v[3] for v in tr.values()]).reshape(-1, 4 * NL)); Y = torch.tensor(np.concatenate([v[6] for v in tr.values()]).reshape(-1).astype('f')); print({k: len(v[3]) for k, v in tr.items()}, len(Y), 'bits')
    U = {'3': [0, 1], '3+12': [0, 1, 2], '3+12+64': [0, 1, 2, 3]}; M = {}
    for n, u in U.items():
        for h in (0, 8, 24): M[f'{"net " + str(h) if h else "linear"} on {n}'] = fit(Fuse(h, u), X, Y, 1500 if h == 0 else 5000)
    print('trained', round(time.time() - T0), flush=True); mz = lambda X: mnt(X.reshape(-1, 404, NL, 4)[..., 0], X.reshape(-1, 404, NL, 4)[..., 1])
    M |= {f'look {n}': (lambda X, i=i: mz(X)[..., i]) for i, n in enumerate(('1', '3x1', '12x2', '64x2'))} | {'smallest error': lambda X: mz(X).gather(-1, X.reshape(-1, 404, NL, 4)[..., 3].argmin(-1, keepdim=True))[..., 0]}
    print(f'{"":20s}', *(f'{w!s:>18s}' for w in te)); print('share flagged at thr .015/.03/.05', *(f'{" ".join(f"{100 * (v[0] >= t).mean():.1f}" for t in (.015, .03, .05)):>18s}' for v in te.values())); print(f'{"first look":20s}', *(f'{100 * v[1].mean():18.3f}' for v in te.values()))
    for n, f in M.items():
        r = []
        for w, v in te.items():
            with torch.no_grad(): b = vit(f(torch.tensor(v[3])).numpy())
            bad = (b != v[4]).any(1); e0 = v[1].ravel(); d = v[0].ravel(); s = []
            for t in (.015, .03, .05): e = e0.copy().astype(bool); k = d[v[2]] >= t; e[v[2][k]] = bad[k]; s.append(f'{100 * e.mean():.3f}')
            r.append(' '.join(s))
        print(f'{n:20s}', *(f'{x:>18s}' for x in r), flush=True)
