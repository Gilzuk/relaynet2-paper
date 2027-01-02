"""Packets whose offsets the device measures itself (sync.py): python gen_sync.py OUT nb|rc CHANNEL SEED N. Other cell -4 to 4 us and -400 to 400 Hz off, own oscillator up to 30 Hz off, noise level told with an error up to 3 dB.
The same packets also go through the receiver with the true offsets (key 'true', full results), to see what the measurement costs."""
import os; os.environ['OMP_NUM_THREADS'] = '1'; import sys; AV = sys.argv[1:]; from sync import *; import time
SYNC = dict(tau=(-4, 4), nu=(-400, 400), mu=(-30, 30), noise=3)
def run(w, ch, seed, n, f, keep=False, **o):
    s, snr, sir = make[w](ch, n, seed, **SYNC); a, b, q, hit = believed(w, ch, s, seed, snr, sir, **o); s['OR'] = (a, b); r = dict(o=go(w, s, f, a, b), true=go(w, s, f, s['tau'], s['nu']), snr=snr, sir=sir, tau=s['tau'], nu=s['nu'], etau=a - s['tau'], enu=b - s['nu'], hit=hit); return (r, s) if keep else r
if __name__ == '__main__':
    torch.set_num_threads(1); out, w, ch, seed, n = AV[:5]; f = lib(w); B = 500; t = time.time(); D = [run(w, ch, int(seed) * 1000 + i, B, f) for i in range(int(n) // B)]; np.savez_compressed(out, **{k: np.concatenate([d[k] for d in D]).astype(D[0][k].dtype if k in ('o', 'true', 'hit') else np.float32) for k in D[0]}); print(out, round(time.time() - t), 's', flush=True)

