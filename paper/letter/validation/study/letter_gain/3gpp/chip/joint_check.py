"""Integer joint attempt (joint.h, compiled for this computer) against link.py on the same blocks: python joint_check.py. Tables shared with cost.py."""
import sys, ctypes, subprocess; from pathlib import Path; HD = Path(__file__).resolve().parent; sys.path.insert(0, str(HD.parent)); from link import *
q_ = lambda a, s: np.round(np.asarray(a) * s).astype(int)
def arr(n, t, v): v = np.asarray(v); f = lambda u: '{' + ','.join(f(w) if u.ndim > 1 else str(int(w)) for w in u) + '}'; return f'static const {t} {n}' + ''.join(f'[{s}]' for s in v.shape) + f'={f(v)};\n'
def tables():
    B = BA[:NP].real; kc = (np.arange(12) - 5.5) / 5.5; bas = np.stack([np.ones(12), kc, 1.5 * kc ** 2 - .6], 1); A = lambda e: (BA[:e].real.T @ BA[:e].real).numpy() / e * 2 ** 24; ph = [math.pi / 2 * ((p % 2) * .5 + .12 + .25 * (p // 2 % 2)) for p in range(4)]; c = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}; z = (X16.conj() * Z16).numpy().round().astype(complex)
    return (arr('PIN', 'int16_t', q_(torch.linalg.solve(B.T @ B + torch.diag(torch.tensor([0., 1., 8.])), B.T).numpy() / 2 ** .5, 4096)) + arr('BAS', 'int16_t', q_(bas, 4096)) + arr('BB', 'int16_t', q_(bas[:, :, None] * bas[:, None], 4096)) + arr('SCI', 'uint8_t', SC) + arr('A32', 'int32_t', q_(A(32), 1)) + arr('A168', 'int32_t', q_(A(168), 1))
        + arr('LAMQ', 'int32_t', q_(LAM, 256)) + arr('EXPT', 'int16_t', q_(np.exp(-(np.arange(130) + .5) / 16), 4096)) + arr('PH', 'int16_t', q_([[math.cos(a), math.sin(a)] for a in ph], 4096)) + arr('CM', 'uint8_t', [c[int(v.real), int(v.imag)] for v in z]))
def quant(y, n0): p = (y.abs() ** 2).mean(1, keepdim=True); u = y / p.sqrt(); return q_(torch.stack([u.real, u.imag], -1).clamp(-7.9, 7.9), 4096).astype(np.int16), np.maximum(q_(n0 / p[:, 0], 2 ** 20), 200).astype(np.int32)
if __name__ == '__main__':
    O = HD / 'build_host'; O.mkdir(exist_ok=True); (O / 'j.c').write_text('#include <stdint.h>\n' + tables() + '#include "../joint.h"\nvoid go(const int16_t*y,const uint8_t*k,int32_t n0,const int16_t*rn,int32_t*o){joint_attempt((void*)y,k,n0,(void*)rn);for(int i=0;i<320;i++)o[i]=LL[i];}\n'); subprocess.run(['gcc', '-O2', '-w', '-shared', '-fPIC', *sys.argv[1:], str(O / 'j.c'), '-o', str(O / 'j.so')], check=True); f = ctypes.CDLL(str(O / 'j.so')).go; P = lambda a: a.ctypes.data_as(ctypes.c_void_p); r = np.random.default_rng(3); torch.set_num_threads(4)
    for kind in ('EPA', 'ETU', 'robot0'):
        for snr, sir in ((20, 0), (20, 8), (10, 5)):
            g = torch.Generator().manual_seed(840000000 + sir); c, x, y, *_ = blocks3(kind, 1000, snr, sir, g); n0 = torch.full((1000,), 10 ** (-snr / 10)); Y, N = quant(y, n0); X = x[:, :NP].numpy().astype(np.uint8).copy(); L = np.zeros((1000, 320), np.int32); R = np.round(r.normal(size=(1000, 4, 2)) / 2 ** .5 * 4096).astype(np.int16)
            for i in range(1000): f(P(Y[i]), P(X[i]), ctypes.c_int32(int(N[i])), P(R[i]), P(L[i]))
            L = torch.tensor(L).float(); L8 = (L / L.abs().mean(1, keepdim=True) * 12).round().clamp(-31, 31); print(kind, snr, sir, 'link.py %.3f  integers %.3f' % (good(joint3(y, x, n0, g)[0], c)[0].float().mean(), good(L8, c)[0].float().mean()), flush=True)

