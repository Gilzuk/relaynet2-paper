"""Both hops against SNR, 0 to 20 dB per hop. Receivers, weights, steps and alarm level frozen as in PROTOCOL_HOPS.md (steps were tuned at 14 and 11 dB). Descriptive, no predictions.
Trials 600000+b, the same at every SNR: halls 300 per speed (5, 20, 40, 70 Hz), Echo64 300. python sweep.py WORKDIR hall|echo SNR,SNR,... ; python sweep.py WORKDIR collect"""
import sys; A2, A3 = sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else ''); from hops import *; import warnings; warnings.filterwarnings('ignore')
if __name__ == '__main__' and A2 != 'collect':
    for s in map(int, A3.split(',')):
        T = time.time(); L = [(w, 600000 + b, s) for w in (('echo',) if A2 == 'echo' else (5, 20, 40, 70)) for b in range(int(os.environ.get('N', 300)))]
        with Pool(int(os.environ.get('J', 4))) as p: z = np.array(p.map(trial, L, chunksize=5))
        np.savez_compressed(CH / f'sweep_{A2}_{s}.npz', z=z.astype('i4')); print(A2, s, 'dB', (z[:, :20].reshape(-1, 5, 4)[:, :, 1].mean(0) * 100 / F).round(3), 'doubtful', (z[:, 20].mean() * 100 / F).round(1), round(time.time() - T), 's', flush=True)
elif __name__ == '__main__':
    rows = []; rel = lambda sh, gs, D: 1 + 2 * sh * sum(n * (D + g) for g, n in gs) / D
    for k, D in (('hall', 22), ('echo', 358)):
        for s in sorted(int(f.stem.split('_')[2]) for f in CH.glob(f'sweep_{k}_*.npz')):
            z = np.load(CH / f'sweep_{k}_{s}.npz')['z'].astype(float); q = z[:, :20].reshape(-1, 5, 4)
            for i, n in enumerate(names):
                sh = (z[:, 20].mean() + q[:, i, 3].mean()) / 2 / F; w = [1, 1, rel(sh, ((3, 1), (12, 2)), D), rel(sh, ((12, 2), (64, 2)), D), 1 + 2 * sum(D + g for g in (3, 12, 64)) / D + 900 / 3 / D][i]; d = (q[:, i, 1] - q[:, 0, 1]) * 100 / F; h = 1.96 * d.std(ddof=1) / len(d) ** .5
                rows.append(dict(channel=k, snr=s, receiver=n, trials=len(z), dest_bad_pct=q[:, i, 1].mean() * 100 / F, dest_ber=q[:, i, 2].mean() / 7600, minus_paper=d.mean(), lo=d.mean() - h, hi=d.mean() + h, doubtful_pct=100 * sh, relative_products=w))
    r = pd.DataFrame(rows); r.to_csv(CH / 'sweep.csv', index=False, float_format='%.5g'); pd.set_option('display.width', 200)
    for v in ('dest_bad_pct', 'dest_ber', 'minus_paper', 'hi', 'lo', 'relative_products'): print(v); print(r.pivot_table(index=['channel', 'snr'], columns='receiver', values=v)[names].round(5).to_string())
