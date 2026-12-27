from cheap import *
def j(a):
    info, t, p, y, D = sim(*a); m = MU[a[0]]; q = raw(y, p, D, dict(out='dfe', mu=m))[1]; k = first(y, p, D, m)[0]; f = lambda v: (decode(mn(v, p)) != info).any(1).sum(); return [f(q), f(k), abs(q - k).max()]
for w, b0, n in (('echo', 290000, 250), ('echo', 300000, 250), ('echo', 250000, 160), (70, 290000, 100)): z = run(j, [(w, b0 + b, 14 if w == 70 else 11) for b in range(n)]); print(w, b0, 'raw', z[:, 0].mean() * 100 / F, 'first', z[:, 1].mean() * 100 / F, 'largest score difference', z[:, 2].max(), 'trials with errors', (z[:, 0] > 0).sum())
