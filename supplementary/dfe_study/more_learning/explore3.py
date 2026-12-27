"""Exploration 3: second linear look. python explore3.py WORKDIR"""
from stage2 import *; mn = lambda q: (lambda a, b: np.sign(a * b) * np.minimum(abs(a), abs(b)))(q[SL], q[P - 1:SL.stop - 1]); V = [(G, s, m, i) for G in (3, 6, 12, 64) for s in (0, 1) for m in (.5, 1) for i in (1, 2)]
def job(a):
    w, b, snr = a; info, t, p, y, D = sim(w, b, snr); q = raw(y, p, D, dict(out='dfe', mu=MU[w]))[1]; r = []
    def add(q): q = q.copy(); q[P - 1] = p[P - 1]; z = mn(q); r.append([(decode(z) != info).any(1).sum(), (np.sign(z) != t[SL] * t[P - 1:SL.stop - 1]).sum()])
    add(q)
    for G, s, m, it in V:
        k = q
        for _ in range(it): k = look(y, p, k, D, MU[w] * m, G, s)
        add(k)
    return r
for w, s, n in ((5, 14, 160), (20, 14, 160), (70, 14, 160), ('echo', 11, 48)):
    z = run(job, [(w, 41000 + b, s) for b in range(n)]).mean(0); print(w, f'first look, min: {100 * z[0, 0] / F:.3f}% {z[0, 1] / 15352:.5f} |', ' | '.join(f'G{v[0]} soft{v[1]} mu{v[2]} x{v[3]}: {100 * a[0] / F:.2f}% {a[1] / 15352:.4f}' for v, a in zip(V, z[1:])), flush=True)
