"""Selector with peeks. Work: a joint attempt is 1, of which SA = 0.6 is spent before the first peek (512 of 848 element updates); a decoding is D, a third of it before the second peek."""
from selector import *
SA = .6
def rules4(d, H, seed=0):
    r = rules(d, H, seed); ok, k = d['ok'], d['ok'].shape[1] - 1; cat = lambda *a: np.concatenate(a, 2); F1 = np.repeat(d['f1'][:, None], k, 1); Z = np.zeros((len(ok), 1, 6), np.float32)
    r['a'] = fit(cat(F1, d['fa']).reshape(len(ok) * k, -1), ok[:, 1:].ravel(), H, seed); r['d0'] = fit(np.c_[d['f1'], d['fd'][:, 0]], ok[:, 0], H, seed); r['d'] = fit(cat(d['f2'], d['fd'][:, 1:]).reshape(len(ok) * k, -1), ok[:, 1:].ravel(), H, seed); return r
def scores4(r, d): n, k = len(d['ok']), d['ok'].shape[1] - 1; cat = lambda *a: np.concatenate(a, 2).reshape(n * k, -1); F1 = np.repeat(d['f1'][:, None], k, 1); return (*scores(r, d), r['a'](cat(F1, d['fa'])).reshape(n, k), r['d0'](np.c_[d['f1'], d['fd'][:, 0]]), r['d'](cat(d['f2'], d['fd'][:, 1:])).reshape(n, k))
def run4(s, ok, t, D):
    p1, pany, pc, pm, pa, q0, qd = s; n, k = pc.shape; first = p1 >= t[0]; full = first & (q0 >= t[5]); good = full & ok[:, 0]; dec = first / 3 + full * 2 / 3; att = np.zeros(n); live = ~good & (pany >= t[1])
    for i in range(k): att += SA * live; go = live & (pa[:, i] >= t[4]); att += (1 - SA) * go; rd = go & (pc[:, i] >= t[2]); fl = rd & (qd[:, i] >= t[6]); dec += rd / 3 + fl * 2 / 3; w = fl & ok[:, i + 1]; good |= w; live = live & ~w & (~go | (pm[:, i] >= t[3]))
    return good, att + D * dec, dec, att
def choose4(s, ok, D, loss, use, rounds=2):
    q = np.r_[.002, .005, .01, .02, .03, .05, .07, .1, .13, .16, .2, .25, .3, .35, .4, .5, .6, .7]; grid = [np.r_[-1e9, np.quantile(v, q)] for v in s]; t = [-1e9] * 7; base = run4(s, ok, t, D)[0].mean(); best = 1e18
    for lim in np.linspace(loss / 4, loss, 4):
        for _ in range(rounds):
            for i in use:
                for v in grid[i]:
                    u = t[:i] + [v] + t[i + 1:]; g, c, *_ = run4(s, ok, u, D)
                    if g.mean() >= base - lim and c.mean() < best - 1e-9: best, t = c.mean(), u
    return t
if __name__ == '__main__':
    S = sys.argv[1]; load = lambda ps: (lambda P: {k: np.concatenate([p[k] for p in P]) for k in P[0]})([np.load(f'{S}/{p}.npz') for p in ps]); torch.set_num_threads(2); C = ('EPA', 'ETU', 'robot0'); tr, dv = load([f'tr_{c}' for c in C]), load([f'dev_{c}' for c in C]); H = int(sys.argv[2]); r = rules4(tr, H); st, sd = scores4(r, tr), scores4(r, dv)
    a = lambda s, y: (lambda o: (np.argsort(o)[y].mean() - np.argsort(o)[~y].mean()) / len(s) + .5)(np.argsort(s, kind='stable')); ok = dv['ok']; print('hidden', H, 'accuracy (AUC): simple before', round(a(sd[0], ok[:, 0]), 4), 'after first round', round(a(sd[5], ok[:, 0]), 4), '| attempt 1 after the starts', round(a(sd[4][:, 0], ok[:, 1]), 4), 'complete', round(a(sd[2][:, 0], ok[:, 1]), 4), 'after first round', round(a(sd[6][:, 0], ok[:, 1]), 4))
    for D in (.3, 1., 3.):
        c0 = run4(sd, ok, [-1e9] * 7, D); print(f'D {D}: no selector correct {c0[0].mean():.4f} work {c0[1].mean():.3f}', end='')
        for n, use in (('four decisions', (0, 1, 2, 3)), ('+ peek in search', (0, 1, 2, 3, 4)), ('+ peek in decoder', (0, 1, 2, 3, 5, 6)), ('+ both', range(7))): g, c, de, at = run4(sd, ok, choose4(st, tr['ok'], D, .002, use), D); print(f' | {n}: {g.mean():.4f}, {c.mean()/c0[1].mean():.3f}', end='')
        print(flush=True)
