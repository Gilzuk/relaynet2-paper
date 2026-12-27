"""Exploration 2. Training trials 30000+, development test 40000+. python explore2.py WORKDIR hidden steps"""
from stage2 import *; import torch, time; torch.set_num_threads(4); torch.manual_seed(1); T0 = time.time()
conds = [(5, 14), (20, 14), (70, 14), ('echo', 11)]; ntr, nte = 100, 300
with Pool(4) as pool:
    tr = pool.map(one2, [(w, 30000 + b, s + d) for w, s in conds for b in range(ntr) for d in [(-2, 0, 2)[b % 3]]], chunksize=4); te = {w: pool.map(one2, [(w, 40000 + b, s) for b in range(nte if w != 'echo' else 100)], chunksize=4) for w, s in conds}
X = torch.tensor(np.concatenate([a[0] for a in tr])); Y = torch.tensor(np.concatenate([a[1] for a in tr]).astype('f')); print('training bits', len(Y), round(time.time() - T0), 's', flush=True)
def prep(X):  # sign symmetric input: fold by sign of q_{t-1}; explicit product and min-sum features for all classifiers
    a, b = X[:, L], X[:, L + 1]; s = torch.sign(a)[:, None]; return torch.cat([X[:, :2 * L + 2] * s, X[:, 2 * L + 2:], (a * b)[:, None], (torch.sign(a * b) * torch.minimum(a.abs(), b.abs()))[:, None], (a * b).unsqueeze(1) / torch.exp(X[:, -2:]), (torch.sign(a * b) * torch.minimum(a.abs(), b.abs())).unsqueeze(1) / torch.exp(X[:, -2:])], 1)
Z = prep(X); m, sd = Z.mean(0), Z.std(0); m[:2 * L + 2] = 0; m[-6:] = 0
def fit(net, steps, lr=3e-3):
    o = torch.optim.Adam(net.parameters(), lr); sch = torch.optim.lr_scheduler.OneCycleLR(o, lr * 2, steps)
    for _ in range(steps): i = torch.randint(len(Y), (8192,)); loss = torch.nn.functional.softplus(-Y[i] * net((Z[i] - m) / sd)[:, 0]).mean(); o.zero_grad(); loss.backward(); o.step(); sch.step()
    return net
D = Z.shape[1]; nets = {'linear, same inputs': fit(torch.nn.Linear(D, 1), 3000)}
for h in map(int, sys.argv[2].split(',')): nets[f'network {h}'] = fit(torch.nn.Sequential(torch.nn.Linear(D, h), torch.nn.Tanh(), torch.nn.Linear(h, 1)), int(sys.argv[3]))
print('trained', round(time.time() - T0), 's', flush=True)
for w, s in conds:
    A = te[w]; res = {}
    def rec(name, f): z = [f(torch.tensor(a[0])) for a in A]; r = frames([(np.asarray(k), a[2]) for k, a in zip(z, A)]); res[name] = r; be = np.mean([(np.where(np.asarray(k) >= 0, 1, -1) != a[1]).mean() for k, a in zip(z, A)]); r0 = res['product (paper)']; dd = r[:, 0] - r0[:, 0]; print(f'{w!s:5s} {name:22s} bad frames {100 * r[:, 0].mean() / F:.3f}%  ({100 * dd.mean() / F:+.3f} +- {196 * dd.std() / len(dd) ** .5 / F:.3f})  bits {r[:, 1].mean() / 7600:.2e}  coded-bit errors {be:.5f}', flush=True)
    a_, b_ = L, L + 1
    rec('product (paper)', lambda X: X[:, a_] * X[:, b_]); rec('min', lambda X: torch.sign(X[:, a_] * X[:, b_]) * torch.minimum(X[:, a_].abs(), X[:, b_].abs()))
    rec('exact formula', lambda X: 2 * torch.atanh((torch.tanh(X[:, a_] / torch.exp(X[:, -1])) * torch.tanh(X[:, b_] / torch.exp(X[:, -1]))).double().clamp(-1 + 1e-12, 1 - 1e-12)))
    for n, net in nets.items(): rec(n, lambda X: net((prep(X) - m) / sd)[:, 0].detach())
print(round(time.time() - T0), 's')
