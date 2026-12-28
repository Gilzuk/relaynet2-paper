"""Packets outside the main setting, real checksum: python gen_more.py OUT nb|rc CHANNEL SEED N 'dict'. dict: snr, sir (number or range, dB); second (dB): a third base station on the same frequency, second dB weaker than the other cell, with its own channel, delay (-4 to 4 us), frequency (-400 to 400 Hz) and identity, in the packet and in the synchronization signals; the SIR counts only the stronger one"""
import os; os.environ['OMP_NUM_THREADS'] = '1'; import sys; AV = sys.argv[1:]; from gen_sync import *; import imp, sync, crc, time
def third(w, kind, n, seed, second):
    """adds the third cell wherever the generators add the other cell (the only call with a delay)"""
    r = np.random.default_rng([seed, 991]); g = torch.Generator().manual_seed(seed + 77); tau, nu = r.uniform(-4e-6, 4e-6, n), r.uniform(-400, 400, n); ch = imp.cells(kind, n, g, w)[1]; amp = 10 ** (-second / 20); through, wave = OLD; st = dict(i=0, j=0)
    def t2(X, c, ta, f, early):
        y = through(X, c, ta, f, early)
        if not np.any(ta): return y
        i = np.arange(st['i'], st['i'] + len(X)); st['i'] += len(X); mu = 0; return y + amp * through(Q[r.integers(0, 4, X.shape)], (ch[0], ch[1][i]) if isinstance(ch, tuple) else ch[i], tau[i], nu[i], early)
    def w2(w_, X, H, ta, f):
        y = wave(w_, X, H, ta, f)
        if not np.any(ta): return y
        m, B = X.shape[:2]; i = np.arange(st['j'], st['j'] + m); st['j'] += m; X3, _ = grid(w_, r.integers(0, 1008 if w_ == 'rc' else 504, m), 2 * r.integers(0, 4, m), r, m, B); H3 = response(w_, kind, None if kind.startswith('robot') else (ch[0], ch[1][i]), m, B, r, False, r.integers(100, 200, m) if kind == 'robot1' else None); return y + amp * wave(w_, X3, H3, tau[i] * 1., nu[i])
    imp.through, sync.wave = t2, w2; return st
OLD = (imp.through, sync.wave)
if __name__ == '__main__':
    torch.set_num_threads(1); out, w, ch, seed, n = AV[:5]; K = eval(AV[5]); se = K.pop('second', None); f = crc.lib(w); B = 500; t = time.time(); D = []
    for i in range(int(n) // B):
        sd = int(seed) * 1000 + i; st = None if se is None else third(w, ch, B, sd, se); s, snr, sir = make[w](ch, B, sd, **SYNC, **K); a, b, q, hit = believed(w, ch, s, sd, snr, sir); assert st is None or (st['i'], st['j']) == (B, B), st; D.append(dict(o=go(w, s, f, a, b), snr=snr.astype(np.float32), sir=sir.astype(np.float32), hit=hit))
    np.savez_compressed(out, **{k: np.concatenate([d[k] for d in D]) for k in D[0]}); print(out, round(time.time() - t), 's', flush=True)
