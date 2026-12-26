"""Larger Monte Carlo run of the SNR sweep. Usage: python mc.py run [part] [frames] [snr ...]; python mc.py merge
Setting as in sweep.py (SIR 8 dB, 13 known and 64 payload symbols). Ten newly trained networks, stored in mc/fit.npz so that every machine tests the
same ones. Classical settings are those chosen in sweep_tuning.csv. Each part uses its own seeds; mc/part{p}_snr{s}.npz holds the
error count of every frame, and merge pools all parts into mc.csv."""
import sys; ARG = sys.argv[1:]; sys.argv[1:] = ['dev']
import explore6 as G, sweep
from explore6 import *
G.B0 = 98000000; G.PAY = (64,); OUT = HERE / 'mc'; OUT.mkdir(exist_ok=True); CORES = os.cpu_count(); NAMES = ['network 32, frozen', 'linear DFE', 'trellis', 'joint, from pilots', 'joint, whole frame, 1 x 4', 'joint, whole frame, 2 x 4', 'joint, whole frame, 8 x 8']
def fits():
    if not (OUT / 'fit.npz').exists():
        J = [(r, 32) for r in range(10)] + [(0, 0)]
        with Pool(CORES) as p: f = dict(zip(J, p.map(G.fit6, J, chunksize=1)))
        np.savez(OUT / 'fit.npz', **{f'W{r}': f[r, 32][0] for r in range(10)}, **{f'v{r}': f[r, 32][1] for r in range(10)}, **{'lin' + repr(k): v for k, v in f[0, 0].items()})
    z = np.load(OUT / 'fit.npz'); return {(r, 32): (z[f'W{r}'], z[f'v{r}']) for r in range(10)}, {(eval(k[3:]) if k[3] == '(' else eval(k[3:])): z[k] for k in z.files if k.startswith('lin')}
def run_part(part, frames, snrs):
    t0 = time.time(); G.NET, G.LIN = fits(); G.CONF = True; t = pd.read_csv(HERE / 'sweep_tuning.csv'); t = t[~t.receiver.str.startswith('network')]; t = t.loc[t.groupby(['snr', 'receiver']).ber.idxmin()]; print('fits', time.time() - t0, flush=True)
    for s in snrs:
        G.PICK = {(s, 8, 64): {r.receiver: (eval(r.setting),) for r in t[t.snr == s].itertuples()}}
        with Pool(CORES) as p: D = pd.DataFrame(p.map(test6, [((s, 8), part * 1000000 + b) for b in range(frames)], chunksize=20))
        k = sorted(D.columns, key=lambda c: (NAMES.index(c[1]), c[2])); np.savez_compressed(OUT / f'part{part}_snr{s}.npz', errors=np.rint(D[k].to_numpy() * 64).astype(np.uint8), receivers=np.array([c[1] for c in k])); print(s, time.time() - t0, flush=True)
def merge():
    rows = []; g = np.random.default_rng(20)
    for s in range(0, 21, 2):
        F_ = [np.load(f) for f in sorted(OUT.glob(f'part*_snr{s}.npz'))]
        if not F_: continue
        E = np.concatenate([f['errors'] for f in F_]) / 64; R = F_[0]['receivers']; n = len(E); net = R == NAMES[0]; C = np.c_[E[:, ~net]]; B = 2000; bc = np.empty((B, C.shape[1])); bn = np.empty(B)
        for i in range(B): w = np.bincount(g.integers(n, size=n), minlength=n) / n; bc[i] = w @ C; bn[i] = (w @ E[:, net])[g.integers(net.sum(), size=net.sum())].mean()
        q = lambda x: np.quantile(x, [.025, .975]); m = E[:, net].mean(); rows.append(dict(snr=s, receiver=NAMES[0], frames=n, ber=m, lo=q(bn)[0], hi=q(bn)[1]))
        for j, r in enumerate(R[~net]): v = q(bn / bc[:, j] - 1); rows.append(dict(snr=s, receiver=r, frames=n, ber=C[:, j].mean(), lo=q(bc[:, j])[0], hi=q(bc[:, j])[1], network_relative=m / C[:, j].mean() - 1, rel_lo=v[0], rel_hi=v[1]))
    d = pd.DataFrame(rows); d.to_csv(HERE / 'mc.csv', index=False, float_format='%.6g'); print(d.pivot_table(index='receiver', columns='snr', values='ber', sort=False).round(4).to_string()); print(d.dropna().query("receiver != 'joint, whole frame, 1 x 4'")[['snr', 'receiver', 'network_relative', 'rel_lo', 'rel_hi']].round(3).to_string())
if __name__ == '__main__':
    if ARG[0] == 'merge': merge()
    else: a = [int(x) for x in ARG[1:]] + [0, 20000][len(ARG) - 1:] if len(ARG) < 3 else [int(x) for x in ARG[1:]]; run_part(a[0], a[1], a[2:] or range(0, 21, 2))
