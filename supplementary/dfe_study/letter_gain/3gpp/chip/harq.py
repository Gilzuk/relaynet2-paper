"""One HARQ retransmission for the NB-IoT block of rx.py. The downlink has no redundancy version (TS 36.212, 6.4.3.2): the second copy carries the same coded bits. Same SNR and SIR, new noise, new data of the other cell and new known elements; the channels of both cells are the same as before (static) or drawn again (new).
Stored from the first copy: its samples and the reliabilities of the best joint attempt so far (smallest residual), or of the simple stage if none was made. The second copy goes through the same receiver, but every decoding uses the sum of both copies.
python harq.py OUT SEED BLOCKS CHANNEL static|new [SNR SIR] -> o: first copy as in rx.py; p: second copy, the same 68 numbers for each number 0 to 4 of joint attempts made on the first copy"""
import sys; _b = sys.argv; sys.argv = ['x']; import os; from rx import *
HOST2 = '''
void go2(int n,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const int16_t*y2,const uint8_t*k2,const int32_t*n2,const int16_t*rn2,const uint8_t*c,int32_t*o){static i32 A[5][320];i32 m,f[8],sp,wk;
 for(int b=0;b<n;b++,y+=336,k+=8,n0++,rn+=32,y2+=336,k2+=8,n2++,rn2+=32,c+=144,o+=5*68){uint32_t S=simple((void*)y,k,&m);feat1((void*)y,S,m,*n0,f);i32 t[320];for(int i=0;i<320;i++)t[i]=(zr[i]*181)>>7;put(A[0],t,noise_simple(S,f),*n0);i32 bs=0x7fffffff;
  for(int a=0;a<4;a++){joint_attempt((void*)y,k,*n0,(void*)(rn+8*a));if(RES<bs){bs=RES;put(A[a+1],LL,noise_joint(),*n0);}else __builtin_memcpy(A[a+1],A[a],sizeof A[0]);}
  S=simple((void*)y2,k2,&m);feat1((void*)y2,S,m,*n2,f);for(int i=0;i<320;i++)t[i]=(zr[i]*181)>>7;put(NEW,t,noise_simple(S,f),*n2);
  for(int u=0;u<5;u++){i32 g[6];if(u){joint_attempt((void*)y2,k2,*n2,(void*)(rn2+8*(u-1)));load(LL,&m);feat2(m,g);put(NEW,LL,noise_joint(),*n2);}
   for(int s=0;s<5;s++){i32*q=o+68*s+(u?14+12*(u-1):0);__builtin_memcpy(OLD,A[s],sizeof OLD);m=load2(&sp,&wk);i32*pk=q+(u?6:8);if(u){for(int i=0;i<6;i++)q[i]=g[i];q[4]=lg(m);q[5]=wk;}else{for(int i=0;i<8;i++)q[i]=f[i];q[4]=lg(m);q[5]=sp;q[7]=wk;}
    i32*p=first_round();peek(p,pk);finish(p);int e=0;for(int i=0;i<144;i++)e+=bits[i]!=c[i];pk[5]=!e;}}}}
'''
def lib2(*fl):
    O = HD / 'build_host'; O.mkdir(exist_ok=True); s = O / f"harq{''.join(fl).replace('=', '')}.so"; f = s.with_suffix('.c')
    if not s.exists() or s.stat().st_mtime < max(p.stat().st_mtime for p in (HD / 'rx.h', HD / 'joint.h', HD / 'harq.h', HD / 'rx.py', Path(__file__))): f.write_text('#include <stdint.h>\n' + tables2() + '#include "../rx.h"\n#include "../harq.h"\n' + HOST2); t = O / f'h{os.getpid()}.so'; subprocess.run(['gcc', '-O2', '-w', '-shared', '-fPIC', *fl, str(f), '-o', str(t)], check=True); t.replace(s)
    return ctypes.CDLL(str(s)).go2
def pair(kind, n, seed, mode, snr=None, sir=None):
    """first copy exactly as signals(kind, n, seed), and the second"""
    a = signals(kind, n, seed, snr, sir); g = torch.Generator().manual_seed(seed); w = [torch.rand(n, generator=g) if v is None else None for v in (snr, sir)]; snr = 5 + 20 * w[0] if snr is None else torch.full((n,), float(snr)); sir = -3 + 18 * w[1] if sir is None else torch.full((n,), float(sir))
    d = torch.randint(0, 2, (n, A), generator=g); c, e = encode(d); assert np.array_equal(c.numpy(), a['C']); torch.randint(0, 4, (n, NP), generator=g); torch.randint(0, 4, (n, NR), generator=g); h, u = channel(kind, n, g); q = torch.Generator().manual_seed(seed + 500_000_000)
    if mode == 'new': h, u = channel(kind, n, q)
    e = e.reshape(n, -1)[:, RM].reshape(n, 160, 2); x = torch.cat([torch.randint(0, 4, (n, NP), generator=q), 2 * e[..., 0] + e[..., 1]], 1); t = lambda v: v[:, None]; y = h[:, SC] * Q[x] + u[:, SC] * 10 ** (-t(sir) / 20) * Q[torch.randint(0, 4, (n, NR), generator=q)] + 10 ** (-t(snr) / 20) * cn(q, n, NR); Y, N = quant(y, 10 ** (-snr / 10))
    return a, dict(Y=Y, K=x[:, :NP].numpy().astype(np.uint8).copy(), N=N, R=np.round(np.random.default_rng([seed, 2]).normal(size=(n, 4, 4, 2)) / 2 ** .5 * 4096).astype(np.int16))
def both(kind, n, seed, mode, f, f2, snr=None, sir=None):
    a, b = pair(kind, n, seed, mode, snr, sir); o = np.zeros((n, 340), np.int32); v = [np.ascontiguousarray(d[k]) for d in (a, b) for k in 'YKNR'] + [np.ascontiguousarray(a['C']), o]; f2(n, *(z.ctypes.data_as(ctypes.c_void_p) for z in v)); return go(a, f), o
def split2(p): return [split(p[:, 68 * s:68 * s + 68]) for s in range(5)]
if __name__ == '__main__':
    torch.set_num_threads(1); out, seed, n, kind, mode = _b[1], int(_b[2]), int(_b[3]), _b[4], _b[5]; P = [float(v) for v in _b[6:8]]; f, f2 = lib(), lib2(); t0 = time.time(); r = [both(kind, 1000, seed * 1000 + i, mode, f, f2, *P) for i in range(n // 1000)]; np.savez_compressed(out, o=np.concatenate([a for a, _ in r]), p=np.concatenate([b for _, b in r])); print(out, n, round(time.time() - t0), 's', flush=True)
