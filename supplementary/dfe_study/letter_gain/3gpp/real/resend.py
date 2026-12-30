"""One resend (HARQ) with the receiver of the letter: other cell not aligned, offsets measured by the device, noise level told with an error, real checksum (gen_crc.py). The older tests ../redcap/harq.py and ../chip/harq.py had aligned cells and compared with the sent bits; their code for adding both copies is used here, for RedCap with one change (CAP): without a limit of the common scale, a much stronger second copy rounds the first one to zero; on a clean link up to 1% of such packets failed, half of them unnoticed as all zeros, which passes the checksum.
First copy: exactly the packet of gen_crc.py with the same seed. Second copy: RedCap redundancy version 2, NB-IoT the same coded bits; same SNR, SIR and offsets, new noise, new error of the noise level, new data of the other cell; the channels of both cells are as before (static) or drawn again (new). The device keeps its measured offsets.
python resend.py OUT nb|rc CHANNEL SEED N measured|assumed ['dict'] (dict: snr, sir, number or range in dB, as in gen_more.py) -> o: first copy as in gen_crc.py; static, new: second copy (for every state the first copy can leave behind); assumed: offset errors of gen.py ('real') in place of the measurement, for training."""
import os; os.environ['OMP_NUM_THREADS'] = '1'; import sys; AV = sys.argv[1:]; from gen_sync import *; from imp import _nre; from recv import rotation; import crc, time, importlib.util, gen
def module(path, name):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); a = sys.argv; sys.argv = ['x']; s.loader.exec_module(m); sys.argv = a; return m
def once(text, a, b, k=1): assert text.count(a) == k, (text.count(a), a[:90]); return text.replace(a, b)
def compiled(name, text):
    O = HM / 'build'; f, so = O / f'{name}.c', O / f'{name}.so'
    if not so.exists() or not f.exists() or f.read_text() != text: t = O / f'{name}_{os.getpid()}.so'; f.write_text(text); subprocess.run(['gcc', '-O2', '-w', '-shared', '-fPIC', str(f), '-o', str(t)], check=True); t.replace(so)
    return ctypes.CDLL(str(so))
import subprocess, ctypes
CAP = 32                                                                                                # chosen on trial packets (seeds 1.691e9) among none, 512, 256, 128, 64, 32
def libs(w):
    """first copy (crc.py, unchanged), second copy"""
    f1 = crc.lib(w)
    if w == 'rc':                                                                                      # harq.py widens the code tables of rc after the first library has been built
        H = module(T3 / 'redcap/harq.py', 'harq_rc'); h = once(H.HOST2, 'const uint8_t*c,int32_t*o){static', 'const uint8_t*c,int32_t*o,const int16_t*of){static'); h = once(h, 'c+=FI0,o+=W2){int it;', 'c+=FI0,o+=W2,of+=312){int it;for(int i=0;i<312;i++)((int16_t*)OR_)[i]=of[i];')
        return H, f1, compiled('rc_resend', '#include <stdint.h>\n' + H.WIDE() + '#include "rc_crc.h"\n' + once(H.COMBINE, 'i32 m=s/(2*NB_*2*ND)+1,w=0;', f'i32 m=s/(2*NB_*2*ND)+1,w=0;if(m>{CAP})m={CAP};') + h)
    H = module(T3 / 'chip/harq.py', 'harq_nb'); c = (HM / 'build/nb_crc.c').read_text(); i = c.index('/* wrap-around rule: after round one'); j = c.index('static int closed('); k = c.index('void go('); extra = c[c.index('static int crc_pass('):k]; h = H.HOST2
    h = once(h, 'const uint8_t*c,int32_t*o){static', 'const uint8_t*c,int32_t*o,const int16_t*of){static'); h = once(h, 'c+=144,o+=5*68){', 'c+=144,o+=5*73,of+=336){for(int i=0;i<336;i++)((int16_t*)OR_)[i]=of[i];'); h = once(h, 'i32*q=o+68*s+', 'i32*q=o+73*s+'); h = once(h, 'peek(p,pk);finish(p);', 'peek(p,pk);o[73*s+68+u]=closed(p,c);finish(p);'); h = once(h, 'pk[5]=!e;', 'pk[5]=(!e)|(crc_pass(bits,144,24,0x864CFB)?2:0);')
    return H, f1, compiled('nb_resend', c[:i] + (T3 / 'chip/harq.h').read_text() + '\n' + extra + h)
def again(w, H, kind, n, seed, s, snr, sir, mode):
    """the second copy of the packets s = make[w](kind, n, seed)"""
    g = torch.Generator().manual_seed(seed + 500_000_000); r = np.random.default_rng([seed, 2, mode == 'new']); ta, nu, mu = s['tau'] * 1e-6, s['nu'], s['mu']; ea = np.clip(-ta, 0, CP[2]); ch = s['chan'] if mode == 'static' else cells(kind, n, g, w); q4 = lambda *a: r.integers(0, 4, a); cg = lambda *a: r.normal(size=a) + 1j * r.normal(size=a)
    at = lambda c, i: (c[0], c[1][i]) if isinstance(c, tuple) else c[i]; part = lambda X, c, t, f: np.concatenate([through(X[i], at(c, i), t[i], f[i], ea[i]) for i in np.array_split(np.arange(n), max(1, n // 50))])
    if w == 'nb':
        _, b = link.encode(torch.tensor(s['C'][:, :link.A].astype(np.int64))); e = b.reshape(n, -1)[:, link.RM].reshape(n, 160, 2).numpy(); x = np.concatenate([q4(n, 8), 2 * e[..., 0] + e[..., 1]], 1); X = np.zeros((n, 16, 12), np.complex64); X[:, _nre[:, 0] + 1, _nre[:, 1]] = Q[x]
        y = part(X, ch[0], np.zeros(n), mu) + part(Q[q4(n, 16, 12)], ch[1], ta, nu + mu) * 10 ** (-sir[:, None, None] / 20); y = y[:, _nre[:, 0], _nre[:, 1]] + 10 ** (-snr[:, None] / 20) * cg(n, 168) / 2 ** .5; n0 = 10 ** (-snr / 10); p = (abs(y) ** 2).mean(1); Y, _ = rx.quant(torch.tensor(y), torch.tensor(n0))
        return dict(Y=Y, K=x[:, :8].astype(np.uint8), N=np.maximum(np.round(told(n0 / p, 3, r) * 2 ** 20), 200).astype(np.int32), R=np.round(r.normal(size=(n, 4, 4, 2)) / 2 ** .5 * 4096).astype(np.int16))
    v = rc.ldpc(s['C'].astype(int)).reshape(n, -1); x = np.concatenate([q4(n, 6, 12), 2 * v[:, H.POS2[:, ::2]] + v[:, H.POS2[:, 1::2]]], 2); X = np.zeros((n, 16, 72), np.complex64); X[:, NBL + 1, NBK] = Q[x]
    y = part(X, ch[0], np.zeros(n), mu) + part(Q[q4(n, 16, 72)], ch[1], ta, nu + mu) * 10 ** (-sir[:, None, None] / 20); y = y[:, NBL, NBK]; y = y + 10 ** (-snr[:, None, None] / 20) * cg(*y.shape) / 2 ** .5; p = (abs(y) ** 2).mean(2, keepdims=True); z = np.stack([(y / p ** .5).real, (y / p ** .5).imag], -1).clip(-7.9, 7.9)
    return dict(Y=np.round(z * 4096).astype(np.int16), K=x[:, :, :12].astype(np.uint8), N=np.maximum(np.round(told(10 ** (-snr[:, None] / 10) / p[:, :, 0], 3, r) * 2 ** 20), 200).astype(np.int32), R=np.round(r.normal(size=(n, 1, 6, 4, 2)) / 2 ** .5 * 4096).astype(np.int16))
def run(w, L, kind, seed, n, how, keep=False, K={}):
    H, f1, f2 = L
    if how == 'measured': s, snr, sir = make[w](kind, n, seed, **SYNC, **K); a, b, _, hit = believed(w, kind, s, seed, snr, sir)
    else: s, snr, sir = make[w](kind, n, seed, **gen.REAL, **K); r = np.random.default_rng(seed + 7); a, b, hit = s['tau'] + r.uniform(-.5, .5, n), s['nu'] + r.uniform(-50, 50, n), np.ones(n, bool)
    d = dict(o=go(w, s, f1, a, b), snr=snr.astype(np.float32), sir=sir.astype(np.float32), hit=hit); R = np.ascontiguousarray(rotation(w, a, b)); P = lambda v: v.ctypes.data_as(ctypes.c_void_p); S2 = {}
    for mode in ('static', 'new'):
        t = S2[mode] = again(w, H, kind, n, seed, s, snr, sir, mode); o = np.zeros((n, 5 * 73 if w == 'nb' else f2.width2()), np.int32); v = [np.ascontiguousarray(z[k]) for z in (s, t) for k in 'YKNR'] + [np.ascontiguousarray(s['C']), o, R]; f2.go2(n, *map(P, v)); d[mode] = o
    return (d, s, S2) if keep else d
if __name__ == '__main__':
    torch.set_num_threads(1); out, w, ch, seed, n, how = AV[:6]; K = eval(AV[6]) if AV[6:] else {}; L = libs(w); B = 500; t = time.time(); D = [run(w, L, ch, int(seed) * 1000 + i, B, how, K=K) for i in range(int(n) // B)]; np.savez_compressed(out, **{k: np.concatenate([d[k] for d in D]) for k in D[0]}); print(out, round(time.time() - t), 's', flush=True)
