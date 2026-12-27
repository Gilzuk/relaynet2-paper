"""Exploration 5: reinforcement learning (policy search by evolution strategies, reward = fewer payload symbol errors) of the adaptation step; Doppler unknown to the policy. python explore5.py WORKDIR iterations"""
from stage2 import *; import time; T0 = time.time()
subprocess.run(f'g++ -O3 -ffast-math -march=native -fPIC -shared {ME}/rl.cpp -o {ME}/rl.so'.split(), check=True); rf = c.ct.CDLL(str(ME / 'rl.so')).rl
rf.argtypes = [c.ct.c_int] * 7 + [N1, c.C] + [N1] * 4; TB = 202; H_ = 6; NP = 1 + 7 * H_
def go(tr, th, h):
    info, t, p, y, D = tr; q = np.empty(len(y)); m = np.zeros(100); b = rf(len(y), *WIN[D], P, TB, h, np.asarray(th, float).copy(), y, p, t, q, m); return b, q, m
def mk(j): w, b = j; return sim(w, b, 14)
DOP = (2, 5, 10, 20, 40, 70)
def ev(j): th, idx = j; return np.mean([np.sqrt(go(TR[i], th, H_)[0]) for i in idx])
def full(j):
    i, ths = j; r = []
    for h, th in ths: b, q, m = go(TE[i], th, h); q[P - 1] = TE[i][2][P - 1]; z = (lambda a, b: np.sign(a * b) * np.minimum(abs(a), abs(b)))(q[SL], q[P - 1:SL.stop - 1]); r.append([b, (decode(z) != TE[i][0]).any(1).sum(), m[:76].mean()])
    return r
with Pool(4) as p_: TR = p_.map(mk, [(w, 70000 + b) for b in range(80) for w in DOP]); TE = p_.map(mk, [(w, 80000 + b) for w in DOP for b in range(200)])
g = np.random.default_rng(3); th = np.zeros(NP); th[1:] = g.normal(size=NP - 1) * .3; mom = np.zeros(NP); v = np.zeros(NP); print('data', round(time.time() - T0), flush=True)
with Pool(4) as p_:
    for k in range(int(sys.argv[2])):
        E = g.normal(size=(24, NP)); idx = g.choice(len(TR), 48, False); r = np.array(p_.map(ev, [(th + s * .15 * e, idx) for e in E for s in (1, -1)], chunksize=2)).reshape(24, 2); G = ((r[:, 0] - r[:, 1])[:, None] * E).mean(0) / .3
        mom = .9 * mom + .1 * G; v = .99 * v + .01 * G ** 2; th -= .012 * mom / (1 - .9 ** (k + 1)) / (np.sqrt(v / (1 - .99 ** (k + 1))) + 1e-8)
        if k % 25 == 0: print(k, round(r.mean(), 4), round(time.time() - T0), flush=True)
    MS = (.0125, .025, .05, .1, .2, .4); ths = [(0, [m]) for m in MS] + [(H_, th)]; z = np.array(p_.map(full, [(i, ths) for i in range(len(TE))], chunksize=8)).reshape(6, 200, 7, 3)
np.save(ME / 'rl_policy.npy', th)
print('bad frames %; rows Doppler, columns steps', MS, 'agent, | best fixed step per trial (oracle)')
for i, w in enumerate(DOP): f = z[i, :, :, 1] * 100 / F; print(w, 'Hz', f.mean(0).round(3), '|', f[:, :6].min(1).mean().round(3), '  mean step of agent', z[i, :, 6, 2].mean().round(3), ' symbol errors', z[i, :, :, 0].mean(0).round(1))
f = z[..., 1].reshape(-1, 7) * 100 / F; print('all', f.mean(0).round(3)); j = f[:, :6].mean(0).argmin(); d = f[:, 6] - f[:, j]; print('agent minus best single step', d.mean().round(3), '+-', (1.96 * d.std() / len(d) ** .5).round(3)); best = np.concatenate([(lambda q: q[:, 6] - q[:, q[:, :6].mean(0).argmin()])(z[i, :, :, 1] * 100 / F) for i in range(6)]); print('agent minus step tuned for each Doppler', best.mean().round(3), '+-', (1.96 * best.std() / len(best) ** .5).round(3)); print(round(time.time() - T0), 's')
