"""Three decisions of a receiver with a simple stage, up to four joint attempts and a CRC, made by a small network, a linear rule or the best single threshold:
  start: decode the simple receiver first, go straight to the joint receiver, or give up (ask for a repetition); check: decode a joint attempt, or drop it unread and try again; stop: after a failed attempt go on or give up.
Cost: J per joint attempt, D per channel decoding (the simple stage and the rules are counted as in COST). Thresholds are chosen on the training blocks: least mean cost with at most LOSS fewer correct blocks than the receiver without a selector."""
import sys, itertools, numpy as np, torch
def scale(X): return X.mean(0), X.std(0) + 1e-6
def fit(X, y, H, seed=0, steps=2500):
    """H hidden tanh units; 0: linear (logistic); -1: the single best feature, either direction"""
    m, s = scale(X)
    if H < 0:
        def auc(v): o = np.argsort(v, kind='stable'); r = np.empty(len(v)); r[o] = np.arange(len(v)); return (r[y].mean() - r[~y].mean()) / len(v)
        a = [auc(X[:, j]) for j in range(X.shape[1])]; j = int(np.argmax(np.abs(a))); return lambda Z: np.sign(a[j]) * Z[:, j]
    torch.manual_seed(seed); T, Y = torch.tensor((X - m) / s).float(), torch.tensor(y).float(); n = torch.nn.Sequential(torch.nn.Linear(X.shape[1], H), torch.nn.Tanh(), torch.nn.Linear(H, 1)) if H else torch.nn.Linear(X.shape[1], 1); o = torch.optim.Adam(n.parameters(), 1e-2)
    for i in range(steps):
        for q in o.param_groups: q['lr'] = 1e-2 * (1 - i / steps) + 1e-5
        j = torch.randint(0, len(T), (1024,)); l = torch.nn.functional.binary_cross_entropy_with_logits(n(T[j])[:, 0], Y[j]); o.zero_grad(); l.backward(); o.step()
    def f(Z):
        with torch.no_grad(): return n(torch.tensor((Z - m) / s).float())[:, 0].numpy()
    f.net = n; return f
def rules(d, H, seed=0):
    ok, f1, f2 = d['ok'], d['f1'], d['f2']; k = ok.shape[1] - 1; g = np.concatenate([np.repeat(f1[:, None], k, 1), f2], 2); fail = ~ok[:, 1:]; later = np.stack([ok[:, i + 2:].any(1) if i + 2 <= k else np.zeros(len(ok), bool) for i in range(k)], 1); use = fail.copy(); use[:, -1] = False
    return dict(simple=fit(f1, ok[:, 0], H, seed), any=fit(f1, ok[:, 1:].any(1), H, seed), check=fit(f2.reshape(-1, f2.shape[2]), ok[:, 1:].ravel(), H, seed), more=fit(g[use], later[use], H, seed))
def scores(r, d): f1, f2 = d['f1'], d['f2']; n, k, _ = f2.shape; g = np.concatenate([np.repeat(f1[:, None], k, 1), f2], 2); return r['simple'](f1), r['any'](f1), r['check'](f2.reshape(n * k, -1)).reshape(n, k), r['more'](g.reshape(n * k, -1)).reshape(n, k)
def run(s, ok, t, J, D):
    """t: thresholds for simple, any, check, more -> correct, cost, decodings, attempts"""
    p1, pa, pc, pm = s; n, k = pc.shape; first = p1 >= t[0]; good = first & ok[:, 0]; dec = first.astype(float); att = np.zeros(n); live = ~good & (pa >= t[1])
    for i in range(k): att += live; rd = live & (pc[:, i] >= t[2]); dec += rd; w = rd & ok[:, i + 1]; good |= w; live = live & ~w & (pm[:, i] >= t[3])
    return good, J * att + D * dec, dec, att
def choose(s, ok, J, D, loss, rounds=3):
    """coordinate search over quantiles of each score"""
    q = np.r_[0, .002, .005, .01, .02, .03, .05, .07, .1, .13, .16, .2, .25, .3, .35, .4, .45, .5, .6, .7]; grid = [np.r_[-1e9, np.quantile(v, q[1:])] for v in s]; t = [-1e9] * 4; base = run(s, ok, t, J, D)[0].mean(); best = 1e18
    for lim in np.linspace(loss / 3, loss, 3):
        for _ in range(rounds):
            for i in range(4):
                for v in grid[i]:
                    u = t[:i] + [v] + t[i + 1:]; g, c, *_ = run(s, ok, u, J, D)
                    if g.mean() >= base - lim and c.mean() < best - 1e-9: best, t = c.mean(), u
    return t
if __name__ == '__main__':
    S = sys.argv[1]; load = lambda ps: (lambda P: {k: np.concatenate([p[k] for p in P]) for k in P[0]})([np.load(f'{S}/{p}.npz') for p in ps]); torch.set_num_threads(4); C = ('EPA', 'ETU', 'robot0'); tr = load([f'{a}_{c}' for a in ('tr', 'tr2') for c in C]); dv = {c: load([f'dev_{c}']) for c in C}; al = load([f'dev_{c}' for c in C]); print('correct', {c: d['ok'].mean(0).round(3).tolist() + [round(d['ok'].any(1).mean(), 3)] for c, d in dv.items()})
    R = {n: rules(tr, H) for n, H in (('threshold', -1), ('linear', 0), ('net 8', 8), ('net 16', 16))}
    for J, D in ((1, .3), (1, 1), (1, 3)):
        for loss in (.002, .005):
            for n, r in R.items():
                st = scores(r, tr); t = choose(st, tr['ok'], J, D, loss); sd = scores(r, al); g, c, de, at = run(sd, al['ok'], t, J, D); g0, c0, d0, a0 = run(sd, al['ok'], [-1e9] * 4, J, D)
                print(f'decoding/attempt {D/J:.1f}, loss {loss}: {n:10s} correct {g.mean():.4f} (all {g0.mean():.4f}) cost {c.mean():.3f} = {c.mean()/c0.mean():.3f} of no selector ({c0.mean():.3f}); decodings {de.mean():.2f} of {d0.mean():.2f}, attempts {at.mean():.2f} of {a0.mean():.2f}', flush=True)

