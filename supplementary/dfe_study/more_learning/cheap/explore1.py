"""python explore1.py WORKDIR"""
from cheap import *
CO = [(A, Fp, G, m) for A, Fp, G in ((0, 0, 3), (0, 3, 3), (1, 3, 3), (3, 3, 3), (3, 6, 6), (6, 12, 12), (3, 12, 12), (3, 64, 64)) for m in (.01, .04)]; FU = [(3, U) for U in (1, 2, 4, 8)]
def job(a):
    info, t, p, y, D = sim(*a); q = raw(y, p, D, dict(out='dfe', mu=MU[a[0]]))[1]; u = soft(q, p); L = [q] + [corr(q, p, u, A, Fp, G, 1, .1, m) for A, Fp, G, m in CO] + [full(y, p, u, D, G, U, MU[a[0]]) for G, U in FU]
    return [fe((mn(k, p), info))[0] for k in L]
N = ['min'] + [f'corr A{a[0]} F{a[1]} G{a[2]} mu{a[3]}' for a in CO] + [f'full G3 update 1/{u}' for _, u in FU]; Z = []
for w, s, n in ((5, 14, 500), (20, 14, 500), (70, 14, 500), ('echo', 11, 160)): Z.append(run(job, [(w, 250000 + b, s) for b in range(n)]) * 100 / F)
print(f'{"":26s}   5 Hz  20 Hz  70 Hz   echo')
for i, n in enumerate(N): print(f'{n:26s}', ' '.join(f'{z[:, i].mean():6.3f}' for z in Z))
