"""As gen_sync.py (same packets for the same seed) with the real checksum of crc.py: python gen_crc.py OUT nb|rc CHANNEL SEED N"""
import os; os.environ['OMP_NUM_THREADS'] = '1'; import sys; AV = sys.argv[1:]; from gen_sync import *; import crc, time
if __name__ == '__main__':
    torch.set_num_threads(1); out, w, ch, seed, n = AV[:5]; f = crc.lib(w); B = 500; t = time.time(); D = []
    for i in range(int(n) // B):
        s, snr, sir = make[w](ch, B, int(seed) * 1000 + i, **SYNC); a, b, q, hit = believed(w, ch, s, int(seed) * 1000 + i, snr, sir); D.append(dict(o=go(w, s, f, a, b), snr=snr.astype(np.float32), sir=sir.astype(np.float32), hit=hit))
    np.savez_compressed(out, **{k: np.concatenate([d[k] for d in D]) for k in D[0]}); print(out, round(time.time() - t), 's', flush=True)

