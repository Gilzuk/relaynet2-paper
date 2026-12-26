"""Fixed-point receivers (rx_q.c) on all frames of pair.py. python fixed.py SIR -> fixed_SIR.npz (bit errors: ten networks, 860 search, 6976 search). Also writes data_q.h for run.py."""
import sys, subprocess, ctypes as ct; from pathlib import Path; HD = Path(__file__).resolve().parent; sys.path.insert(0, str(HD.parent)); AV = sys.argv[1:]; sys.argv[1:] = ['x']
import numpy as np, torch; from multiprocessing import Pool
def arr(x): x = np.asarray(x); return '{' + ','.join(arr(v) if x.ndim > 1 else str(int(v)) for v in x) + '}'
def dec(t, nm, x): return f'static const {t} {nm}' + ''.join(f'[{i}]' for i in np.shape(x)) + f'={arr(x)};\n'
def header(net, W0, lam, frames=None, st=None, cfg=None):
    p = {k: v.numpy() for k, v in torch.load(net, weights_only=True).items()}; P = lambda k: np.stack([p[f'rnn.{k}_l0'], p[f'rnn.{k}_l0_reverse']]); mx = max(np.abs(P('weight_ih')).max(), np.abs(P('weight_hh')).max(), np.abs(p['out.weight']).max()); WB = int(np.floor(np.log2(32767 / mx))); WB = min(WB, 11); q = lambda x, b: np.round(np.asarray(x, float) * 2 ** b).astype(np.int64)
    h = f'#pragma GCC diagnostic ignored "-Wunused-variable"\n#include <stdint.h>\n#define WB {WB}\n#define LAMQ {int(lam)}\n#define bo {int(q(p["out.bias"][0], 12 + WB))}\n' + dec('int16_t', 'tab', np.append(q(np.tanh(np.arange(257) / 32), 12), 4096)) + dec('int32_t', 'inv', np.round(2 ** 20 / (np.arange(83) + lam)))
    h += dec('int16_t', 'Wih', q(P('weight_ih'), WB)) + dec('int16_t', 'Whh', q(P('weight_hh'), WB)) + dec('int32_t', 'bi', q(P('bias_ih'), 12 + WB)) + dec('int32_t', 'bh', q(P('bias_hh'), 12 + WB)) + dec('int16_t', 'wo', q(p['out.weight'][0], WB)) + dec('int32_t', 'W0', q(W0, 20))
    if frames: h += f'#define NF {len(frames[0])}\n#define C0 {",".join(map(str, cfg[0]))}\n#define C1 {",".join(map(str, cfg[1]))}\n' + dec('int16_t', 'Z', zq(frames[1])) + dec('int16_t', 'S', frames[0]) + dec('int16_t', 'ST0', st[0]) + dec('int16_t', 'ST1', st[1])
    return h, mx, WB
def zq(z): return np.clip(np.round(np.asarray(z, float) * 4096), -32767, 32767).astype(np.int16).reshape(len(z), -1)
def starts(b, j, P): g = np.random.default_rng([b, j]); q = np.array([g.normal(size=(3, 2)) for _ in range(P)]); return np.clip(np.round(q / np.linalg.norm(q, axis=(1, 2))[:, None, None] * 32768), -32767, 32767).astype(np.int16).ravel()
def lib(net, W0, lam, name):
    B = HD / 'build_native'; B.mkdir(exist_ok=True); D = B / name; D.mkdir(exist_ok=True); h, mx, wb = header(net, W0, lam); (D / 'data_q.h').write_text(h); subprocess.run(['gcc', '-O3', '-march=native', '-shared', '-fPIC', f'-I{D}', str(HD / 'rx_q.c'), '-o', str(D / 'rx.so')], check=True); return str(D / 'rx.so'), mx, wb
pt = lambda a: a.ctypes.data_as(ct.c_void_p)
def job(a):
    so, z, s, b0, cf, nets = a; L = [ct.CDLL(x) for x in so]; r = []; t = np.zeros(82, np.int16)
    for i in range(len(z)):
        e = []
        for l in L: l.network(pt(z[i]), pt(s[i]), pt(t)); e.append(l.errors(pt(t), pt(s[i])))
        for j, c in enumerate(cf): L[0].search(pt(z[i]), pt(s[i]), pt(starts(b0 + i, j, c[0])), *c, pt(t)); e.append(L[0].errors(pt(t), pt(s[i])))
        r.append(e)
    return r
if __name__ == '__main__':
    import pair, fair, gru, time; t0 = time.time(); sir = int(AV[0]); W0 = fair.prior(); (lo, l0), (hi, l1) = pair.best(860, sir), pair.best(6976, sir); assert l0 == l1; d = np.load(HD.parent / f'pair_{sir}.npz'); z, s = zq(d['z']), d['s'].astype(np.int16)
    so = [lib(HD.parent / f'gru/h10_s{q}.pt', W0, l0, f's{q}_{sir}') for q in range(1, 11)]; print('largest |z|', np.abs(d['z']).max(), 'largest weight, bits', [(round(float(m), 1), w) for _, m, w in so][:10])
    with Pool(4) as p: r = np.concatenate(p.map(job, [([x[0] for x in so], z[i:i + 250], s[i:i + 250], i, (lo, hi), 0) for i in range(0, len(z), 250)]))
    np.savez_compressed(HD / f'fixed_{sir}.npz', e=r.astype(np.uint8)); torch.set_num_threads(2); S, Z = torch.tensor(d['s'], dtype=torch.float32), torch.tensor(d['z']); f = np.stack([gru.errors(gru.load(HD.parent / f'gru/h10_s{q}.pt'), Z, S).numpy() for q in range(1, 11)] + [d['e'][:, 0], d['e'][:, 1]], 1); ok = lambda x: [(x[:, :10] == 0).mean().round(4), (x[:, 10] == 0).mean().round(4), (x[:, 11] == 0).mean().round(4)]
    print(sir, 'error-free: float', ok(f), 'fixed', ok(r), 'bit errors float', f[:, :10].mean().round(3), f[:, 10:].mean(0).round(3), 'fixed', r[:, :10].mean().round(3), r[:, 10:].mean(0).round(3), round(time.time() - t0), 's')
