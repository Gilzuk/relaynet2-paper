"""NB-IoT block sent in R copies, R = 1 to 2048 (TS 36.213, table 16.4.1.3-2). Four copies in a row carry the same symbols (TS 36.211, 10.2.3.1 and 10.2.3.4) and are averaged by the receiver.
Other cell: same = it repeats too, so its data symbols are equal in the four copies (its known elements are not); random = its symbols differ in every copy (interferenceRandomisationConfig, or ordinary traffic).
Signal: weak = SNR per copy 5 to 25 dB minus 10 log10 R (R chosen for the distance); strong = 5 to 25 dB per copy whatever R. SIR per copy -3 to 15 dB. Channels: EPA and ETU fading at 1 Hz (constant within 4 ms), robot: a device that stands still.
python rep.py OUT SEED BLOCKS CHANNEL same|random weak|strong R -> N = 1: o as in rx.py; N > 1 groups: o[n, 32]: 8 features and 5 of the peek, correct (simple stage of all groups), then for joint attempts on half and on all groups 6 features and correct"""
import sys; _b = sys.argv; sys.argv = ['x']; import os; from rx import *
HOST3 = '''
/* one group: exactly go() of rx.py, except for the samples of the known elements in the search */
void go1(int n,const int16_t*y,const int16_t*z,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o){for(int b=0;b<n;b++,y+=336,z+=16,k+=8,rn+=32,c+=144,o+=68){
 int32_t m;uint32_t S=simple((void*)y,k,&m);feat1((void*)y,S,m,n0[b],o);int32_t*p=first_round();peek(p,o+8);finish(p);int e=0;for(int i=0;i<144;i++)e+=bits[i]!=c[i];o[13]=!e;pilots(0,(void*)y,k);view((void*)y,(void*)z);H_INIT=HG[0];
 for(int t=0;t<4;t++){int32_t*q=o+14+12*t;joint_attempt(YJ,k,n0[b],(void*)(rn+8*t));load(LL,&m);feat2(m,q);p=first_round();peek(p,q+6);finish(p);e=0;for(int i=0;i<144;i++)e+=bits[i]!=c[i];q[11]=!e;}H_INIT=0;}}
void go3(int n,int N,int W,const int16_t*y,const int16_t*yp,const uint8_t*k,const int32_t*n0,const int32_t*sc,const int16_t*rn,const uint8_t*c,int32_t*o){for(int b=0;b<n;b++,y+=N*336,yp+=N*16,k+=N*8,n0+=N,sc+=N,rn+=N*8,c+=144,o+=32){
 for(int i=0;i<320;i++)ACC[i]=0;i32 f[8]={0},sp,wk;for(int g=0;g<N;g++)pilots(g,(void*)(y+336*g),k+8*g);smooth(N,W,sc);for(int g=0;g<N;g++)group(g,(void*)(y+336*g),k+8*g,n0[g],f);i32 m=load3(&sp,&wk);for(int i=0;i<8;i++)o[i]=f[i]/N;o[4]=lg(m);o[5]=sp;o[7]=wk;
 i32*p=first_round();peek(p,o+8);finish(p);int e=0;for(int i=0;i<144;i++)e+=bits[i]!=c[i];o[13]=!e;if(!e&&!ALL)continue;i32 h[6]={0};
 for(int t=0;t<2;t++){int a=t?N/2:0,z=t?N:N/2;for(int g=a;g<z;g++)attempt(g,(void*)(y+336*g),(void*)(yp+16*g),k+8*g,n0[g],(void*)(rn+8*g),h);i32*q=o+14+7*t;m=load3(&sp,&wk);for(int i=0;i<4;i++)q[i]=h[i]/z;q[4]=lg(m);q[5]=wk;p=first_round();finish(p);e=0;for(int i=0;i<144;i++)e+=bits[i]!=c[i];q[6]=!e;}}}
'''
def lib3():
    O = HD / 'build_host'; O.mkdir(exist_ok=True); s = O / 'rep.so'; f = s.with_suffix('.c')
    if not s.exists() or s.stat().st_mtime < max(p.stat().st_mtime for p in (HD / 'rx.h', HD / 'joint.h', HD / 'rep.h', HD / 'rx.py', Path(__file__))): f.write_text('#include <stdint.h>\n#define ALL 0\n' + tables2() + '#define H_INIT H_INIT\n#include "../rep.h"\n' + HOST3); t = O / f'r{os.getpid()}.so'; subprocess.run(['gcc', '-O2', '-w', '-shared', '-fPIC', str(f), '-o', str(t)], check=True); t.replace(s)
    return ctypes.CDLL(str(s))
_n8 = [(5, 0), (5, 6), (6, 3), (6, 9), (12, 0), (12, 6), (13, 3), (13, 9)]; _dd = [(l, k) for l in range(14) for k in range(12) if (l, k) not in _n8]; _pp = np.random.default_rng(0).permutation(160); NRS2 = [8 + int(np.where(_pp == _dd.index((l, k + 1)))[0][0]) for l, k in _n8]      # known elements of the other cell, one subcarrier further
def fading(kind, n, N, r, g):
    """two cells -> (n, N, 12)"""
    if kind.startswith('robot'): return [np.repeat(h.numpy()[:, None], N, 1) for h in channel(kind, n, g)]
    d, p = np.array(PDP[kind][0]) * 1e-9, 10 ** (np.array(PDP[kind][1]) / 10); p = p / p.sum(); E = np.exp(-2j * np.pi * d[:, None] * np.arange(12) * 15e3); t = np.arange(N) * 4e-3; out = []
    for _ in range(2): a, b = r.uniform(0, 2 * np.pi, (2, n, len(p), 16, 1)); w = np.exp(1j * (2 * np.pi * np.cos(a) * t + b)).sum(2) / 4; out.append(np.einsum('ntg,t,tk->ngk', w, p ** .5, E))
    return out
def make(kind, n, seed, inter, signal, R, snr=None, sir=None):
    r = np.random.default_rng([seed, R]); g = torch.Generator().manual_seed(seed); G = min(R, 4); N = max(R // 4, 1); q = Q.numpy(); qs = lambda *s: q[r.integers(0, 4, s)]
    snr = r.uniform(5, 25, n) if snr is None else np.full(n, float(snr)); sir = r.uniform(-3, 15, n) if sir is None else np.full(n, float(sir)); snr = snr - (10 * np.log10(R) if signal == 'weak' else 0); c, d = encode(torch.randint(0, 2, (n, A), generator=g)); e = d.reshape(n, -1)[:, RM].reshape(n, 160, 2).numpy(); h, u = fading(kind, n, N, r, g); K = r.integers(0, 4, (n, N, 8)); x = np.concatenate([K, np.repeat((2 * e[..., 0] + e[..., 1])[:, None], N, 1)], 2)
    b = qs(n, N, 168); av = lambda *s: (r.binomial(G, .5, (*s, 2)) * 2 - G) @ np.array([1, 1j]) / 2 ** .5 / G                               # mean of G random symbols
    if G > 1: b = b if inter == 'same' else av(n, N, 168); b[:, :, NRS2] = av(n, N, 8)
    w = lambda *s: (r.normal(size=s) + 1j * r.normal(size=s)) / 2 ** .5; bk = qs(n, N, G, 8); wk = w(n, N, G, 8) * G ** .5; b[:, :, :8] = bk.mean(2)      # known elements: every copy
    s0 = 10 ** (-snr / 10) / G; f = lambda v: v[:, None, None]; y = h[:, :, SC] * q[x] + u[:, :, SC] * f(10 ** (-sir / 20)) * b + f(s0 ** .5) * (wn := np.concatenate([wk.mean(2), w(n, N, 160)], 2)); p = (abs(y) ** 2).mean(2); z = y / p[..., None] ** .5; first = (y[:, :, :8] + u[:, :, SC[:8]] * f(10 ** (-sir / 20)) * (bk[:, :, 0] - b[:, :, :8]) + f(s0 ** .5) * (wk[:, :, 0] - wn[:, :, :8])) / p[..., None] ** .5; st = lambda z: q_(np.stack([z.real, z.imag], -1).clip(-7.9, 7.9), 4096).astype(np.int16)
    return dict(Y=st(z), Z=st(first), K=K.astype(np.uint8), N=np.maximum(q_(s0[:, None] / p, 2 ** 20), 200).astype(np.int32), S=np.maximum(q_(p ** -.5, 4096), 1).astype(np.int32), R=np.round(r.normal(size=(n, 4 if N == 1 else N, 4, 2)) / 2 ** .5 * 4096).astype(np.int16), C=c.numpy().astype(np.uint8).copy())
WIN = lambda N: 4 if N <= 64 else 16                                                                 # groups per channel estimate: 16 or 64 ms
def run(s, N, f):
    n = len(s['C']); o = np.zeros((n, 68 if N == 1 else 32), np.int32); v = [np.ascontiguousarray(s[k]) for k in ('YZKNRC' if N == 1 else 'YZKNSRC')] + [o]; a = [z.ctypes.data_as(ctypes.c_void_p) for z in v]; f.go1(n, *a) if N == 1 else f.go3(n, N, WIN(N), *a); return o
def split3(o): return dict(f1=o[:, :8], fd0=o[:, 8:13], f2=np.stack([o[:, 14:20], o[:, 21:27]], 1), ok=np.c_[o[:, 13], o[:, 20], o[:, 27]].astype(bool))
if __name__ == '__main__':
    torch.set_num_threads(1); out, seed, n, kind, inter, signal, R = _b[1], int(_b[2]), int(_b[3]), _b[4], _b[5], _b[6], int(_b[7]); N = max(R // 4, 1); m = max(1, min(1000, 4000 // N)); m = min(m, n); f = lib3(); t0 = time.time(); o = np.concatenate([run(make(kind, m, seed * 1000 + i, inter, signal, R), N, f) for i in range(-(-n // m))]); np.savez_compressed(out, o=o); print(out, len(o), round(time.time() - t0, 1), 's', flush=True)
