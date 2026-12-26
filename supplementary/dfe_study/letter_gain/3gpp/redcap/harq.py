"""One retransmission for the RedCap packet of rc.py (HARQ, TS 38.212): first transmission redundancy version 0, second RV 2, which starts at bit 25 ZC of the circular buffer of 50 ZC. Same coding, interleaving, resources, SNR, SIR; new noise, new data of the other cell. The channels of both cells are the same as before (static) or drawn again (new).
The receiver keeps the reliabilities of the first transmission (of the joint attempt if it made one, else of the simple stage), adds those of the second, and decodes the longer code (41 instead of 19 rows of the base graph).
python harq.py OUT SEED PACKETS CHANNEL static|new [SNR SIR] -> o: first transmission as in rc.py; p: per packet, for both stored reliabilities, simple stage and joint attempt of the second transmission: correct, iterations, weak, failed checks; then per block the 7 numbers of the simple stage and the joint attempt"""
import sys; _b = sys.argv; import rc; from rc import *
NARROW = lib()                                                                                       # built with the tables of the first transmission, before they are widened
RV2, CB = 25 * ZC, 50 * ZC; _d = (RV2 + np.arange(2 * EB)) % CB; _d = _d[(_d < FI0 - 2 * ZC) | (_d >= FI1 - 2 * ZC)][:EB]; SENT2 = _d + 2 * ZC; POS2 = np.stack([np.stack([SENT2[REI[b]], SENT2[EB // 2 + REI[b]]], 1).ravel() for b in range(NB_)])
BG_ = np.loadtxt(HR / 'bg2_set4.csv', delimiter=',', skiprows=1, dtype=int); rc.NCOL = NCOL = max(SENT.max(), SENT2.max()) // ZC + 1; rc.NROW = NROW = NCOL - NSYS; BG_ = BG_[BG_[:, 0] < NROW]; BG_[:, 2] %= ZC; rc.BG = BG = BG_; rc.NEDGE = NEDGE = len(BG)
WIDE = lambda: rc.tables() + arr('POS2', 'uint16_t', POS2)
COMBINE = '''
static i32 OLD[NB_][2*ND];
/* reliabilities of both transmissions, added where a bit was sent twice, on one scale */
static i32 load2(void){uint64_t s=0;for(int b=0;b<NB_;b++)for(int i=0;i<2*ND;i++)s+=(uint32_t)(LS[b][i]<0?-LS[b][i]:LS[b][i])+(uint32_t)(OLD[b][i]<0?-OLD[b][i]:OLD[b][i]);i32 m=s/(2*NB_*2*ND)+1,w=0;for(int i=0;i<NCOL*ZC;i++)in_[i]=0;for(int i=FI0;i<FI1;i++)in_[i]=63;
 for(int q=0;q<2;q++)for(int b=0;b<NB_;b++)for(int i=0;i<2*ND;i++){int k=q?POS2[b][i]:POS[b][i];i32 z=(i32)(((i64)(q?LS:OLD)[b][i]*12)/m)+in_[k];if(z>31)z=31;if(z<-31)z=-31;in_[k]=z;}
 for(int q=0;q<2;q++)for(int b=0;b<NB_;b++)for(int i=0;i<2*ND;i++){i32 z=in_[q?POS2[b][i]:POS[b][i]];w+=(z<0?-z:z)<3;}return w;}
'''
HOST2 = '''
#define W2 (4*(3+IT)+NB_*7)
int width2(void){return W2;}
static void jt(const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,i32*f){for(int b=0;b<NB_;b++){joint_attempt((void*)(y+b*NEL*2),k+b*NPI,n0[b],(void*)(rn+b*8));uint32_t pw=0;for(int i=NPI;i<NEL;i++){int u=y[(b*NEL+i)*2],v=y[(b*NEL+i)*2+1];pw+=(uint32_t)(u*u+v*v)>>8;}
  i32 r=(i32)pw+2*RES;if(r<1)r=1;uint32_t h=0,g=0;for(int s=0;s<12;s++){h+=(uint32_t)(HT[s][0]*HT[s][0]+HT[s][1]*HT[s][1])>>6;g+=(uint32_t)(GT[s][0]*GT[s][0]+GT[s][1]*GT[s][1])>>6;}if(f){f[b*7+3]=lg(r);f[b*7+4]=lg(h);f[b*7+5]=lg(g);f[b*7+6]=1;}i32 v=(r/ND)<<4;put(b,LL,v>n0[b]?v:n0[b]);}}
void go2(int n,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const int16_t*y2,const uint8_t*k2,const int32_t*n2,const int16_t*rn2,const uint8_t*c,int32_t*o){static i32 A[2][NB_][2*ND];i32 g[3];
 for(int a=0;a<n;a++,y+=NB_*NEL*2,k+=NB_*NPI,n0+=NB_,rn+=NB_*8,y2+=NB_*NEL*2,k2+=NB_*NPI,n2+=NB_,rn2+=NB_*8,c+=FI0,o+=W2){int it;
  for(int b=0;b<NB_;b++)simple(b,(void*)(y+b*NEL*2),k+b*NPI,n0[b],g);__builtin_memcpy(A[0],LS,sizeof LS);jt(y,k,n0,rn,0);__builtin_memcpy(A[1],LS,sizeof LS);
  for(int u=0;u<2;u++){i32*f=o+4*(3+IT);if(!u)for(int b=0;b<NB_;b++)simple(b,(void*)(y2+b*NEL*2),k2+b*NPI,n2[b],f+b*7);else jt(y2,k2,n2,rn2,f);
   for(int s=0;s<2;s++){__builtin_memcpy(OLD,A[s],sizeof OLD);i32*q=o+(2*s+u)*(3+IT);q[2]=load2();q[0]=decode(c,&it,q+3);q[1]=it;}}}}
'''
def lib2():
    O = HR / 'build_host'; s, f = O / 'harq.so', O / 'harq.c'
    if not s.exists() or s.stat().st_mtime < max(p.stat().st_mtime for p in (HR / 'rc.h', HR / 'rc.py', HR.parent / 'chip/joint.h', Path(__file__))): f.write_text('#include <stdint.h>\n' + WIDE() + '#include "../rc.h"\n' + COMBINE + HOST2); t = O / f'harq{os.getpid()}.so'; subprocess.run(['gcc', '-O2', '-w', '-shared', '-fPIC', str(f), '-o', str(t)], check=True); t.replace(s)
    return ctypes.CDLL(str(s))
import os
def second(kind, n, seed, snr, sir, w, mode):
    """second transmission of the packets of rc.packets(kind, n, seed): code words w"""
    g = torch.Generator().manual_seed(seed); h, u = channel(kind, n, g)                              # the channels of the first transmission
    if mode == 'new': h, u = channel(kind, n, torch.Generator().manual_seed(seed + 500_000_000))
    r = np.random.default_rng([seed, 2]); qq = Q.numpy(); ix = np.arange(NB_)[:, None] * 12 + SCI; k = r.integers(0, 4, (n, NB_, NPI)); x = np.concatenate([k, 2 * w[:, POS2[:, ::2]] + w[:, POS2[:, 1::2]]], 2)
    y = h[:, ix] * qq[x] + u[:, ix] * 10 ** (-sir[:, None, None] / 20) * qq[r.integers(0, 4, x.shape)] + 10 ** (-snr[:, None, None] / 20) * (r.normal(size=x.shape) + 1j * r.normal(size=x.shape)) / 2 ** .5; p = (abs(y) ** 2).mean(2, keepdims=True); z = np.stack([(y / p ** .5).real, (y / p ** .5).imag], -1).clip(-7.9, 7.9)
    return dict(Y=q_(z, 4096).astype(np.int16), K=k.astype(np.uint8), N=np.maximum(q_(10 ** (-snr[:, None] / 10) / p[:, :, 0], 2 ** 20), 200).astype(np.int32), R=np.round(r.normal(size=(n, TRY, NB_, 4, 2)) / 2 ** .5 * 4096).astype(np.int16))
def both(kind, n, seed, mode, f, snr=None, sir=None):
    a, snr, sir, w = packets(kind, n, seed, snr, sir); b = second(kind, n, seed, snr, sir, w, mode); o = np.zeros((n, f.width2()), np.int32); P = lambda v: np.ascontiguousarray(v).ctypes.data_as(ctypes.c_void_p); keep = [np.ascontiguousarray(d[k]) for d in (a, b) for k in 'YKNR'] + [np.ascontiguousarray(a['C'])]; f.go2(n, *(v.ctypes.data_as(ctypes.c_void_p) for v in keep), P(o)); return go(a, NARROW), o
def split2(o):
    """[stored][stage 0 simple, 1 joint]; the same names as rc.split, with the stored state as a second index"""
    m = 4 * (3 + IT); h = o[:, :m].reshape(-1, 2, 2, 3 + IT); b = o[:, m:].reshape(-1, NB_, 7); return [dict(ok=h[:, s, :, 0].astype(bool), it=h[:, s, :, 1], weak=h[:, s, :, 2], bad=h[:, s, :, 3:], b0=b[:, :, :3], bt=b[:, :, None, 3:]) for s in (0, 1)]
if __name__ == '__main__':
    torch.set_num_threads(1); out, seed, n, kind, mode = _b[1], int(_b[2]), int(_b[3]), _b[4], _b[5]; P = [float(v) for v in _b[6:8]]; f = lib2(); t0 = time.time(); r = [both(kind, min(500, n), seed * 1000 + i, mode, f, *P) for i in range(max(1, n // 500))]; np.savez_compressed(out, o=np.concatenate([a for a, _ in r]), p=np.concatenate([b for _, b in r])); print(out, n, round(time.time() - t0), 's', flush=True)
