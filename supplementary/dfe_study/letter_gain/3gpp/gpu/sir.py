"""Results against SIR in 2 dB steps, on a GPU. Receivers and selectors of the letter, unchanged (as big.py test), new packets; SNR uniform as in the letter (NB-IoT 5 to 25 dB, RedCap 0 to 20 dB). Descriptive.
python sir.py nb|rc CHANNEL PART PACKETS -> out/sir_...npz; python sir.py collect -> sir.csv, sir_mean.csv"""
import sys; B_ = sys.argv[1:]; sys.argv = ['x']; from big import *
def sweep(w, ch, part, n):
    check(w); sel = load_sel(w); base = (985000000 if w == 'nb' else 990000000) + 1000000 * CH[w].index(ch) + 10000 * part; m = 4 + 2 * len(sel); N, S, P = np.zeros(9, int), np.zeros((9, m)), np.zeros((9, m, m)); t = time.time()
    for i in range(n // BATCH):
        o, snr, sir = draw(w, ch, BATCH, base + i); v = vector(w, o, sel); b = np.minimum((sir + 3) // 2, 8).astype(int)
        for q in range(9): x = v[b == q]; N[q] += len(x); S[q] += x.sum(0); P[q] += x.T @ x
        if i % 5 == 0: print(w, ch, (i + 1) * BATCH, round(time.time() - t), 's', flush=True)
    np.savez(O / f'sir_{w}_{ch}_{part}.npz', n=N, s=S, p=P)
if B_[0] == 'collect':
    import pandas as pd; R, M = [], []
    for w in CH:
        Z = {ch: [sum(np.load(f)[k] for f in sorted(O.glob(f'sir_{w}_{ch}_*.npz')) if not f.stem.endswith('_99')) for k in 'nsp'] for ch in CH[w]}; Z['mean'] = [sum(Z[ch][i] for ch in CH[w]) for i in range(3)]
        for ch, (n, s, p) in Z.items():
            for q in range(9): (M if ch == 'mean' else R).append(row(measures(w, n[q], s[q], p[q], 3), receiver=w, channel=ch, sir_from=-3 + 2 * q))
    for r, f in ((R, 'sir'), (M, 'sir_mean')): pd.DataFrame(r).to_csv(HG / f'{f}.csv', index=False, float_format='%.6g')
    print(pd.DataFrame(M).round(4).to_string())
else: sweep(B_[0], B_[1], int(B_[2]), int(B_[3]))
