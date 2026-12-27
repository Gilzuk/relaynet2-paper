"""Exploration 1, development trials only. python explore1.py WORKDIR hall5|hall70|echo K,R lists -> prints"""
from learn import *; import time
w, KR = sys.argv[2], [tuple(map(int, a.split(','))) for a in sys.argv[3].split(':')]; n = int(sys.argv[4]); mus = [float(a) for a in sys.argv[5].split(',')]
os_ = [dict(out=o, H=12, K=k, R=r, mu=m, mup=.1, mur=m) for o in ('dfe', 'linear', 'tanh', 'logistic') for k, r in KR for m in mus]; T = time.time()
z = run(echo2, [(b, 11, os_) for b in range(3000, 3000 + n)]) if w == 'echo' else run(hall2, [(b, int(w[4:]), os_) for b in range(20000, 20000 + n)])
for o, a in zip(os_, z.mean(0)): print(f"{w} {o['out']:9s} K={o['K']} R={o['R']} mu={o['mu']}: bad frames {100 * a[0] / F:.2f}%  symbol errors {a[2] / 15352:.5f}  not linear {a[1] / 15352:.5f}")
print(round(time.time() - T), 's')
