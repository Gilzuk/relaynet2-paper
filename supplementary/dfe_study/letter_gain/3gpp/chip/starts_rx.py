"""NB-IoT receiver with stored starts (starts_nb.json): everything of rx.py, rx_sel.py and full.py with the table added.
python starts_rx.py log OUT SEED BLOCKS CHANNEL new|old   (training log; old: the letter's starts, same blocks)
python starts_rx.py parts linear|network OPT F -> starts_parts*.csv; python starts_rx.py train H SEED F new|old; python starts_rx.py chip linear|network F -> starts_chip_*.csv"""
import sys; A_ = sys.argv[1:]; sys.argv = ['x']; import json, pickle; import rx; from rx import *; import full as FU, rx_sel as R, selector, pandas as pd
torch.set_num_threads(1); LO = -2 ** 31; ZTAB = lambda f='starts_nb.json': '#define STARTS\n' + arr('ZT', 'int16_t', np.array(json.load(open(HD / f)))); CH = ('EPA', 'ETU', 'robot0')
tab0 = rx.tables2; tabs = lambda new: ZTAB() + tab0() if new else tab0()
def lib2(new, tag=''):
    O = HD / 'build_host'; f, so = O / f'sr{int(new)}{tag}.c', O / f'sr{int(new)}{tag}.so'; f.write_text('#include <stdint.h>\n' + tabs(new) + '#include "../rx.h"\n' + rx.HOST); subprocess.run(['gcc', '-O2', '-w', '-shared', '-fPIC', str(f), '-o', str(so)], check=True); return ctypes.CDLL(str(so)).go
R.fit = lambda x, y, h, s: selector.fit(x, y, h, s, 10000 if h else 4000)
def load(F, new, n, C=CH): return split(np.concatenate([np.load(f'{F}/{new}_{m}_{c}.npz')['o'] for m in n for c in C]))
def parts(new, opt, k): return pd.read_csv(HD / f'starts_parts{opt}_{k}.csv')['cycles' if new else 'cycles_letter_starts'].to_numpy()
def mix(n, seed): p = [signals(c, n, seed + i) for i, c in enumerate(CH)]; return {k: np.concatenate([q[k] for q in p]) for k in 'YKNRC'}
if __name__ == '__main__':
    if A_[0] == 'log':
        out, seed, n, kind, w = A_[1], int(A_[2]), int(A_[3]), A_[4], A_[5]; f = {k: lib2(k == 'new', f'{seed}') for k in w.split(',')}; o = {k: [] for k in f}
        for i in range(n // 1000):
            s = signals(kind, 1000, seed * 1000 + i); [o[k].append(go(s, f[k])) for k in f]
        for k in f: np.savez_compressed(f'{out}/{k}_{A_[6]}_{kind}.npz', o=np.concatenate(o[k]))
    if A_[0] == 'parts':                                                                            # both receivers on the same 72 blocks: the cycles of an attempt depend on the block (9% between two sets of 24). Trained weights: random ones make a judgement look too cheap
        from concurrent.futures import ThreadPoolExecutor; k, opt, F = A_[1:4]; H = 16 if k == 'network' else 0; T = {}
        for new in (True, False):
            FU.tables2 = lambda: tabs(new); w = 'new' if new else 'old'; o = pickle.load(open(f'{F}/{w}_{H}_0.pkl', 'rb')); S = [mix(8, 896000000 + 100000 * i) for i in range(3)]; fu = lambda i: FU.full(opt, o, [LO] * 6, S[i], True, f'{k}_starts_{w}{i}'); X = [fu(i) for i in range(3)] if len(A_) > 4 else list(ThreadPoolExecutor(2).map(fu, range(3))); f = lib2(new, k + opt); same = all(np.array_equal(np.c_[tuple(R.run(R.scores(o, h), h['ok'], [LO] * 6)[:4])].astype(int), B[:, 1:5]) for (B, _), h in ((x, split(go(s, f))) for x, s in zip(X, S))); n = np.array([B[:, 4].sum() for B, _ in X]); P = np.array([p[:8] for _, p in X]); T[w] = np.r_[P[:, :6].mean(0), n @ P[:, 6:] / n.sum()]; print(opt, k, w, 'same decisions on the chip', same, 'attempts', n.tolist(), T[w].round().tolist(), flush=True)
        pd.DataFrame(dict(part=['simple', 'features 1', 'one judgement', 'round 1', 'peek', 'rounds 2 and 3', 'joint attempt', 'features 2'], cycles=T['new'], cycles_letter_starts=T['old'])).to_csv(HD / f'starts_parts{opt}_{k}.csv', index=False, float_format='%.6g')
    if A_[0] in ('train', 'tune'):
        H, seed, F, w = int(A_[1]), int(A_[2]), A_[3], A_[4]; f = f'{F}/{w}_{H}_{seed}.pkl'; k = 'network' if H else 'linear'; o = R.train(load(F, w, ['tr0', 'tr1', 'tr2', 'tr3']), H, seed) if A_[0] == 'train' else pickle.load(open(f, 'rb')); th = load(F, w, ['th']); o['T'] = R.curve(R.scores(o, th), th['ok'], parts(w == 'new', '-O3', k), (60e6,))[0]; pickle.dump(o, open(f, 'wb')); print(w, H, seed, o['T'], flush=True)
    if A_[0] == 'chip':
        k, F = A_[1:3]; FU.tables2 = lambda: tabs(True); o = pickle.load(open(f"{F}/new_{16 if k == 'network' else 0}_0.pkl", 'rb')); s = mix(12, 897100000); h = split(go(s, lib2(True, 'chip' + k))); B, _ = FU.full('-O3', o, o['T'], s, False, k + '_startsrun'); r = R.run(R.scores(o, h), h['ok'], o['T']); m = R.cycles(r, parts(True, '-O3', k), 1); print(k, 'same decisions and results', np.array_equal(np.c_[r[0], r[1], r[2], r[3]].astype(int), B[:, 1:5]), 'attempts', r[3].sum(), 'cycles chip/parts %.4f' % (B[:, 5].sum() / m.sum())); pd.DataFrame(np.c_[B, m], columns=['block', 'correct', 'first_rounds', 'full_decodings', 'joint_attempts', 'cycles', 'cycles_from_parts']).to_csv(HD / f'starts_chip_{k}.csv', index=False, float_format='%.0f')
