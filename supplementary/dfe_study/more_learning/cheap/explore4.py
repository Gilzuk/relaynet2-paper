"""Alarm level and which looks: python explore4.py WORKDIR (after explore3.py gen); saves cheap.pt"""
from pipe import *; torch.set_num_threads(4); TS = (.006, .009, .012, .015, .02)
def g(a):
    torch.set_num_threads(1); d, e, fl, X, info, b, _ = hard(a, TS[0]); r = [[len(fl) * 0, e.sum()] for _ in ()]; r = []
    for m in M.values():
        with torch.no_grad(): bad = (vit(m(torch.tensor(X)).numpy()) != info).any(1) if len(fl) else np.zeros(0, bool)
        for t in TS: k = d[fl] >= t; r.append(e.sum() - e[fl[k]].sum() + bad[k].sum())
    return r + [e.sum()] + [(d >= t).sum() for t in TS]
tr = torch.load('/tmp/claude-0/s/310643518120/scratchpad/cheap_train.pt', weights_only=False); X = torch.tensor(np.concatenate([v[3] for v in tr.values()]).reshape(-1, 4 * NL)); Y = torch.tensor(np.concatenate([v[6] for v in tr.values()]).reshape(-1).astype('f'))
M = {f'{h or "linear"} {n}': fit(Fuse(h, u), X, Y, 1500 if not h else 4000) for n, u in (('3+12', [0, 1, 2]), ('all', [0, 1, 2, 3]), ('12+64', [0, 2, 3])) for h in (0, 8)}
torch.save({k: v.state_dict() for k, v in M.items()}, CH / 'cheap.pt'); torch.set_num_threads(1); R = {}
with Pool(4) as p:
    for w, n in ((5, 700), (20, 700), (70, 700), ('echo', 350)): R[w] = np.array(p.map(g, [(w, 295000 + b, 11 if w == 'echo' else 14) for b in range(n)], chunksize=4)) * 100 / F
k = len(M) * len(TS); print('alarm', TS); print('flagged %', {w: z[:, k + 1:].mean(0).round(1).tolist() for w, z in R.items()}); print('first look', {w: z[:, k].mean().round(3) for w, z in R.items()})
for i, m in enumerate(M): print(f'{m:12s}', {w: z[:, i * len(TS):(i + 1) * len(TS)].mean(0).round(3).tolist() for w, z in R.items()})
