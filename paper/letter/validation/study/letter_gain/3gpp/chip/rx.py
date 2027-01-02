"""Integer receiver (rx.h) on simulated blocks: features and outcome of every stage for the selector. python rx.py OUT SEED BLOCKS CHANNEL (as sel_data.py: SNR 5 to 25 dB, SIR -3 to 15 dB per block)"""
import sys; from joint_check import *
HOST = '''
void go(int n,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o){for(int b=0;b<n;b++,y+=336,k+=8,rn+=32,c+=144,o+=68){
 int32_t m;uint32_t S=simple((void*)y,k,&m);feat1((void*)y,S,m,n0[b],o);int32_t*p=first_round();peek(p,o+8);finish(p);int e=0;for(int i=0;i<144;i++)e+=bits[i]!=c[i];o[13]=!e;
 for(int t=0;t<4;t++){int32_t*q=o+14+12*t;START(t)joint_attempt((void*)y,k,n0[b],(void*)(rn+8*t));load(LL,&m);feat2(m,q);p=first_round();peek(p,q+6);finish(p);e=0;for(int i=0;i<144;i++)e+=bits[i]!=c[i];q[11]=!e;}}}
'''
CBT = [int(''.join('1' if bin((2 * j) & gg).count('1') % 2 else '0' for gg in G3), 2) for j in range(32)]
def tables2(): return tables() + arr('RMI', 'uint16_t', RM) + arr('CB', 'uint8_t', CBT)
def lib(*fl):
    O = HD / 'build_host'; O.mkdir(exist_ok=True); s = O / f'rx{len(fl)}.so'; t = '#include <stdint.h>\n' + tables2() + '#include "../rx.h"\n' + HOST; f = O / f'rx{len(fl)}.c'
    if not s.exists() or s.stat().st_mtime < max((HD / 'rx.h').stat().st_mtime, (HD / 'joint.h').stat().st_mtime, Path(__file__).stat().st_mtime): f.write_text(t); subprocess.run(['gcc', '-O2', '-w', '-shared', '-fPIC', *fl, str(f), '-o', str(s)], check=True)
    return ctypes.CDLL(str(s)).go
def signals(kind, n, seed, snr=None, sir=None):
    g = torch.Generator().manual_seed(seed); snr = 5 + 20 * torch.rand(n, generator=g) if snr is None else torch.full((n,), float(snr)); sir = -3 + 18 * torch.rand(n, generator=g) if sir is None else torch.full((n,), float(sir)); c, x, y, *_ = blocks3(kind, n, snr, sir, g); Y, N = quant(y, 10 ** (-snr / 10))
    return dict(Y=Y, K=x[:, :NP].numpy().astype(np.uint8).copy(), N=N, R=np.round(np.random.default_rng(seed).normal(size=(n, 4, 4, 2)) / 2 ** .5 * 4096).astype(np.int16), C=c.numpy().astype(np.uint8).copy())
def go(s, f): n = len(s['Y']); o = np.zeros((n, 68), np.int32); P = lambda a: a.ctypes.data_as(ctypes.c_void_p); f(n, *(P(np.ascontiguousarray(s[k])) for k in 'YKNRC'), P(o)); return o
def split(o): a = o[:, 14:62].reshape(-1, 4, 12); return dict(f1=o[:, :8], f2=a[:, :, :6], fd0=o[:, 8:13], fd=a[:, :, 6:11], ok=np.c_[o[:, 13], a[:, :, 11]].astype(bool))
if __name__ == '__main__':
    torch.set_num_threads(1); out, seed, n, kind = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; f = lib(*sys.argv[5:]); t0 = time.time(); np.savez_compressed(out, o=np.concatenate([go(signals(kind, 1000, seed * 1000 + i), f) for i in range(n // 1000)])); print(out, n, round(time.time() - t0), 's', flush=True)

