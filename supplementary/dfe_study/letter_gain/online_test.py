"""Online training on known packets of a new site, against the classical receiver with the same packets; see PROTOCOL.md, part "Online training".
python online_test.py classical [frames]   -> online_frames.npz (frames, not in the repository), online_classical.csv
python online_test.py network JOB OF       -> online_part{JOB}.csv; the trainings are shared out over OF processes
python online_test.py loop                 -> online_loop.csv: trigger, training in the background, switch"""
import sys, time; ARGV = sys.argv[1:]; sys.argv[1:] = ['x']
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; SIRS = (8, 12); SETS = 3; NMAX = 1024; NS = (64, 256, 1024); STEPS = {64: 600, 256: 1000, 1024: 2000}; PILOT, TUNE, TEST = 110000000, 111000000, 112000000
def classical(N):
    import fair_more as M, fair
    from fair_more import G, LIN_A, level, frame2, link2, search, configs, PRI, MEAS, BUD, cells, TC, Pool
    global task
    NT = min(1000, N); P_ = min(NMAX, N); M.AMP[1.2] = 1.; out = {}; rows = []; W_old = fair.prior(); C = [(c, l) for c in configs(BUD) for l in PRI]
    def task_(a):
        b, sir, B, cf = a; s, z = frame2(b, 20, sir, B); kn = s.copy(); kn[13:] = 0; return s, z, [np.sum(t[13:77] * t[12:76] != s[13:77] * s[12:76]) for (c, l), w in cf for t in [search(z, kn, w, l, np.random.default_rng(b), *c)]]
    task = task_
    def many(n, sir, B, cf):
        with Pool(4) as p: r = p.map(run_task, [(b, sir, B, cf) for b in range(n)], chunksize=10)
        return np.stack([a[0] for a in r]).astype(np.int8), np.stack([a[1] for a in r]).astype(np.float32), np.array([a[2] for a in r])
    for kind, sir in [('strong', s) for s in SIRS] + [('', 8)]:
        M.COND = (1.2, kind); k = f'{kind or "trained"}{sir}'; fits = {(0, 0): W_old}
        if kind:
            for j in range(SETS):
                s, z, _ = many(P_, sir, PILOT + j * 100000, []); out[f'ps_{k}_{j}'], out[f'pz_{k}_{j}'] = s, z
                for n in NS: X = np.concatenate([cells(a.astype(float), 2, 82, *TC) for a in s[:n]]); Y = np.concatenate([a[2:] for a in z[:n]]).astype(float); fits[n, j] = np.linalg.solve(X.T @ X + 1e-3 * np.eye(8), X.T @ Y)
        for n in (0,) + (NS if kind else ()):
            _, _, e = many(NT, sir, TUNE, [(c, fits[n, 0]) for c in C]); best = {m: C[int(np.argmin(f(e).mean(0) * (1 if m == 'ber' else -1)))] for m, f in MEAS}; F = [(best[m], fits[n, j]) for j in range(SETS if n else 1) for m, _ in MEAS]
            s, z, e = many(N, sir, TEST, F); out[f's_{k}'], out[f'z_{k}'] = s, z; e = e.reshape(N, -1, 3); out[f'e_{k}_{n}'] = e.astype(np.uint8)
            rows.append(dict(site=kind or 'trained', sir=sir, pilots=n, **{m: f(e[:, :, i]).mean() for i, (m, f) in enumerate(MEAS)}, search=str(best['packets0']))); print(rows[-1], round(time.time() - t0), flush=True)
    np.savez(HERE / 'online_frames.npz', **out); pd.DataFrame(rows).to_csv(HERE / 'online_classical.csv', index=False, float_format='%.6g')
def run_task(a): return task(a)
def err(net, s, z): import torch, gru; return np.concatenate([gru.errors(net, torch.tensor(z[i:i + 1000]), torch.tensor(s[i:i + 1000]).float()).numpy() for i in range(0, len(s), 1000)])
def network(job, of):
    import torch; torch.set_num_threads(1); import gru, online; c = np.load(HERE / 'online_frames.npz'); rows = []; (HERE / 'online_nets').mkdir(exist_ok=True)
    J = [(sir, q, j, n, st) for sir in SIRS for q in (1, 2, 3) for j in range(SETS) for n in NS for st in ('trained', 'scratch') if st == 'trained' or j == 0]
    for sir, q, j, n, st in J[job::of]:
        k = f'strong{sir}'; torch.manual_seed(500 + q); net = gru.Net(10) if st == 'scratch' else gru.load(HERE / f'gru/h10_s{q}.pt'); s, z = torch.tensor(c[f'ps_{k}_{j}'][:n]).float(), torch.tensor(c[f'pz_{k}_{j}'][:n]); t = time.time(); a, step = online.adapt(net, s, z, 5e-3, STEPS[n], 64, seed=j); t = time.time() - t
        if st == 'trained': torch.save(a.state_dict(), HERE / f'online_nets/{k}_n{n}_s{q}_p{j}.pt')
        for w, x in (('before', net), ('after', a)): e = err(x, c[f's_{k}'], c[f'z_{k}']); rows.append(dict(sir=sir, seed=q, set=j, pilots=n, start=st, when=w, step=step, seconds=t, ber=e.mean() / 64, packets0=(e == 0).mean(), packets3=(e <= 3).mean()))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(HERE / f'online_part{job}.csv', index=False, float_format='%.6g')
def loop(W=100, LEVEL=.7, N=256, EVERY=4, DELAY=500):
    """packets arrive one by one; the check sum (CRC) tells which are correct. Fewer than LEVEL of the last W correct: ask for N known packets, one in EVERY, and go on
    receiving with the present coefficients; train a copy in the background (DELAY packets); switch between two packets if the copy is better on held-out known packets.
    Stored sets of coefficients are tried first, on the first 32 known packets."""
    import torch; torch.set_num_threads(4); import gru; from collections import deque; c = np.load(HERE / 'online_frames.npz'); rows = []; g = np.random.default_rng(31)
    for sir in SIRS[:1]:
        for q in (1, 2, 3):
            for j in range(SETS):
                nets = {'first': gru.load(HERE / f'gru/h10_s{q}.pt')}; nets['new'] = gru.Net(10); nets['new'].load_state_dict(torch.load(HERE / f'online_nets/strong{sir}_n{N}_s{q}_p{j}.pt', weights_only=True)); nets['new'].eval()
                good = {(n, k): err(net, c[f's_{k}{sir}'], c[f'z_{k}{sir}']) == 0 for n, net in nets.items() for k in ('trained', 'strong')}; line = ['trained'] * 1000 + ['strong'] * 3000 + ['trained'] * 1500; pick = g.integers(0, 5000, len(line)); now, bank, last, wait, ev = 'first', ['first'], deque(maxlen=W), None, []; hist = []
                for t, k in enumerate(line):
                    pilot = wait is not None and wait['got'] < N and (t - wait['t0']) % EVERY == 0
                    if pilot:
                        wait['got'] += 1; wait['idx'].append(pick[t])
                        if wait['got'] == 32 and len(bank) > 1:
                            sc = {n: good[n, k][wait['idx']].mean() for n in bank}; b = max(sc, key=sc.get)
                            if b != now and sc[b] >= LEVEL: now = b; ev.append((t, 'back to stored set')); wait = None; last.clear()
                        if wait and wait['got'] == N: wait['ready'] = t + DELAY
                    else: r = good[now, k][pick[t]]; last.append(r)
                    hist.append((t, k, pilot, now, bool(good[now, k][pick[t]]) and not pilot, bool(good['first', k][pick[t]])))
                    if wait and wait.get('ready') == t:
                        h = wait['idx'][:N // 5]
                        if 'new' not in bank and good['new', k][h].mean() > good[now, k][h].mean(): now = 'new'; bank.append('new'); ev.append((t, 'switch to new set'))
                        else: ev.append((t, 'kept'))
                        wait = None; last.clear(); quiet = t + 1000
                    if wait is None and len(last) == W and np.mean(last) < LEVEL and (len(ev) == 0 or t > ev[-1][0] + 1000 or 'stored' in ev[-1][1] or k == 'trained'): wait = dict(t0=t + 1, got=0, idx=[]); ev.append((t, 'trigger'))
                rows.append(pd.DataFrame(hist, columns=['packet', 'site', 'pilot', 'set', 'correct', 'correct_without']).assign(seed=q, pilots=j)); print(q, j, ev, flush=True)
    d = pd.concat(rows); d['block'] = d.packet // 100; e = d.groupby('block').agg(site=('site', 'first'), pilots=('pilot', 'mean'), delivered=('correct', 'mean'), without=('correct_without', 'mean')).reset_index(); e.to_csv(HERE / 'online_loop.csv', index=False, float_format='%.6g'); print(e.to_string())
if __name__ == '__main__':
    t0 = time.time()
    if ARGV[0] == 'classical': classical(int(ARGV[1]) if len(ARGV) > 1 else 5000)
    elif ARGV[0] == 'network': network(int(ARGV[1]), int(ARGV[2]))
    elif ARGV[0] == 'loop': loop()
