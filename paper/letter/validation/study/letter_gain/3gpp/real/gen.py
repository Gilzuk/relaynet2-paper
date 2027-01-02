"""Packets through the receivers with offsets: python gen.py OUT nb|rc CHANNEL SEED N ideal|real|uncorrected. Uncorrected: the packets of 'real' (same seed), but the receiver takes both offsets as zero. Real: other cell -4 to 4 us and -200 to 200 Hz off, measured with errors up to 0.5 us and 50 Hz; device's own oscillator up to 30 Hz off; noise level told with an error up to 3 dB (all uniform)."""
import sys; AV = sys.argv[1:]; from recv import *; import time
REAL = dict(tau=(-4, 4), nu=(-200, 200), mu=(-30, 30), noise=3)
def run(w, ch, seed, n, cond, f, keep=False):
    s, snr, sir = make[w](ch, n, seed, **(REAL if cond != 'ideal' else {})); r = np.random.default_rng(seed + 7); e = (r.uniform(-.5, .5, n), r.uniform(-50, 50, n)) if cond != 'ideal' else (0, 0); s['OR'] = (s['tau'] + e[0], s['nu'] + e[1]) if cond != 'uncorrected' else (0 * s['tau'], 0 * s['nu']); o = go(w, s, f, *s['OR']); return (o, snr, sir, s) if keep else (o, snr, sir)
if __name__ == '__main__':
    torch.set_num_threads(1); out, w, ch, seed, n, cond = AV; f = lib(w); B = 500; t = time.time(); D = [run(w, ch, int(seed) * 1000 + i, B, cond, f) for i in range(int(n) // B)]; np.savez_compressed(out, o=np.concatenate([d[0] for d in D]), snr=np.concatenate([d[1] for d in D]).astype(np.float32), sir=np.concatenate([d[2] for d in D]).astype(np.float32)); print(out, round(time.time() - t), 's', flush=True)

