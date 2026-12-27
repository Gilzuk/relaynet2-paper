"""Can doubt select frames, and does a relook from stored weights work? All frames are computed; selection is applied afterwards. python explore2.py WORKDIR"""
from cheap import *
OPT = [(G, k) for G in (3, 12, 64) for k in (1, 2)]
def job(a):
    info, t, p, y, D = sim(*a); mu = MU[a[0]]; q, s = first(y, p, D, mu); z = mn(q, p); b = decode(z); r = [doubt(z, b), (b != info).any(1)]; u0 = soft(q, p)
    for G, k in OPT:
        zz = np.empty(404 * F)
        for f in range(F):
            v, u = q, u0
            for _ in range(k): v = relook(y, p, u, D, mu, G, f, s[f], q); u = u0.copy(); w = slice(P + 404 * (f - 1), P + 404 * (f + 1)); u[w] = soft(v, p)[w]
            zz[404 * f:404 * (f + 1)] = mn(v, p)[404 * f:404 * (f + 1)]
        bb = decode(zz); r += [(bb != info).any(1), doubt(zz, bb)]
    return np.array(r, float)
for w, s, n in ((5, 14, 400), (20, 14, 400), (70, 14, 400), ('echo', 11, 100)):
    z = run(job, [(w, 251000 + b, s) for b in range(n)]).transpose(1, 0, 2).reshape(2 + 2 * len(OPT), -1); d, e = z[:2]; o = np.argsort(-d); print(f'{w}: first look {100 * e.mean():.3f}%  wrong frames caught when checking the most doubtful', ' '.join(f'{x}%: {100 * e[o[:int(len(o) * x / 100)]].sum() / e.sum():.0f}%' for x in (1, 2, 5, 10, 20)))
    for i, (G, k) in enumerate(OPT): b, db = z[2 + 2 * i:4 + 2 * i]; print(f'   relook G{G} x{k}: all frames {100 * b.mean():.3f}%;', ' '.join(f'top {x}%: {100 * (b[o[:(m := int(len(o) * x / 100))]].sum() + e[o[m:]].sum()) / len(o):.3f} (keep the less doubtful {100 * (np.where(db < d, b, e)[o[:m]].sum() + e[o[m:]].sum()) / len(o):.3f})' for x in (2, 5, 10)), flush=True)
