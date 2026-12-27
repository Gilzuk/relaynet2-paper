"""Exploration 6: as explore4 with four times the training channels and test trials, and linear fusion trained per condition as the strongest classical rival. python explore6.py WORKDIR"""
import explore4 as E; from explore4 import *; import time; T0 = time.time(); torch.set_num_threads(4); torch.manual_seed(2)
def lk(a): X, Y, _ = looks(a); i = np.random.default_rng(a[1]).choice(len(Y), 5000, False); return X[i], Y[i]
def fit(net, X, Y, steps, lr=1e-2):
    o = torch.optim.Adam(net.parameters(), lr); sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, steps)
    for _ in range(steps): i = torch.randint(len(Y), (8192,)); loss = torch.nn.functional.softplus(-Y[i] * net(X[i])).mean(); o.zero_grad(); loss.backward(); o.step(); sch.step()
    return net.eval()
def test(a):
    torch.set_num_threads(1); X, _, info = looks(a); X = torch.tensor(X); r = []
    with torch.no_grad():
        for n, f in RULES.items(): f = f[a[0]] if isinstance(f, dict) else f; r.append(fe((f(X).numpy(), info))[0])
    return r
RULES = {'paper (product)': lambda X: X[:, 0] * X[:, 1]} | {n: (lambda X, i=i: Zs(X)[:, i]) for i, n in enumerate(['look 1', 'look 2, 3 later', 'look 2, 12 later', 'look 2, 64 later'])} | {'smallest error': lambda X: Zs(X).gather(1, X[:, [3, 7, 11, 15]].argmin(1, keepdim=True))[:, 0]}
if __name__ == '__main__':
    with Pool(4) as p: tr = {w: p.map(lk, [(w, 100000 + b, s + (-2, 0, 2)[b % 3]) for b in range(480)], chunksize=8) for w, s in conds}
    D = {w: (torch.tensor(np.concatenate([a[0] for a in t])), torch.tensor(np.concatenate([a[1] for a in t]).astype('f'))) for w, t in tr.items()}; X, Y = (torch.cat([D[w][i] for w in D]) for i in (0, 1)); print(len(Y), 'bits', round(time.time() - T0), flush=True)
    RULES |= {'linear fusion': fit(Net(0), X, Y, 1500), 'linear, per speed': {w: fit(Net(0), *D[w], 1000) for w in D}, 'network 8': fit(Net(8), X, Y, 5000), 'network 24': fit(Net(24), X, Y, 7000)}
    torch.save({k: v.state_dict() for k, v in RULES.items() if isinstance(v, Net)}, ME / 'explore6.pt'); print('trained', round(time.time() - T0), flush=True); torch.set_num_threads(1)
    for w, s in conds:
        with Pool(4) as p: z = np.array(p.map(test, [(w, 200000 + b, s) for b in range(1200 if w != 'echo' else 300)], chunksize=8)) * 100 / F
        print(w, round(time.time() - T0), 's'); names = list(RULES)
        for ref in ('network 8', 'network 24'):
            j = names.index(ref); print(' ', ref, f'{z[:, j].mean():.3f}%, minus:', '; '.join(f'{n} ({z[:, i].mean():.3f}) {(z[:, j] - z[:, i]).mean():+.3f}+-{1.96 * (z[:, j] - z[:, i]).std() / len(z) ** .5:.3f}' for i, n in enumerate(names) if n != ref), flush=True)
