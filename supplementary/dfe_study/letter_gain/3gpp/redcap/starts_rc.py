"""Stored starts for RedCap (../chip/starts.h, one attempt): python starts_rc.py search SEED OUT PACKETS SECONDS; python starts_rc.py compare FILES; python starts_rc.py check"""
import sys; A_ = sys.argv[1:]; sys.argv = ['x']; from rc import *; torch.set_num_threads(1); KIND = ('TDL-A30', 'TDL-C300', 'robot0'); FLAT = np.tile(np.array([4096, 0, 0, 0, 0, 4096, 0, 0, 0, 0, 0, 0]), (4, 1))
HS = '''
void set(const int16_t*z){memcpy(ZT,z,sizeof ZT);}
void att(int n,int all,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o){for(int a=0;a<n;a++,y+=NB_*NEL*2,k+=NB_*NPI,n0+=NB_,rn+=NB_*8,c+=FI0,o++){int it;i32 f[3],F[IT];
 for(int b=0;b<NB_;b++)simple(b,(void*)(y+b*NEL*2),k+b*NPI,n0[b],f);
 if(all)for(int b=0;b<NB_;b++){joint_attempt((void*)(y+b*NEL*2),k+b*NPI,n0[b],(void*)(rn+b*8));uint32_t pw=0;for(int i=NPI;i<NEL;i++){int u=y[(b*NEL+i)*2],v=y[(b*NEL+i)*2+1];pw+=(uint32_t)(u*u+v*v)>>8;}i32 r=(i32)pw+2*RES;if(r<1)r=1;i32 v=(r/ND)<<4;put(b,LL,v>n0[b]?v:n0[b]);}
 load();*o=decode(c,&it,F);}}
'''
def build(tag): O = HR / 'build_host'; O.mkdir(exist_ok=True); f, so = O / f'ss{tag}.c', O / f'ss{tag}.so'; f.write_text('#include <stdint.h>\n#include <string.h>\n#define STARTS\nstatic int16_t ZT[1][4][12];\n' + tables() + '#include "../rc.h"\n' + HS); subprocess.run(['gcc', '-O2', '-w', '-shared', '-fPIC', str(f), '-o', str(so)], check=True); return ctypes.CDLL(str(so))
P = lambda a: a.ctypes.data_as(ctypes.c_void_p); cut = lambda s, m: {q: np.ascontiguousarray(v[m]) for q, v in s.items()}
def att(f, z, s, all_=1): z = np.ascontiguousarray(np.asarray(z).astype(np.int16)); f.set(P(z)); n = len(s['Y']); o = np.zeros(n, np.int32); f.att(n, all_, *(P(s[k]) for k in 'YKNRC'), P(o)); return o > 0
def fails(f, k, n, seed): s = cut(packets(k, n, seed)[0], slice(None)); b = att(f, FLAT, s, 0); return cut(s, ~b), b.mean()
def shapes(n, seed):
    kc = (np.arange(12) - 5.5) / 5.5; B = np.stack([np.ones(12), kc, 1.5 * kc ** 2 - .6], 1); g = torch.Generator().manual_seed(seed); h = np.concatenate([channel(k, n, g)[1][:, :12] for k in KIND]); c = h @ np.linalg.pinv(B).T; z = c[:, 1:] / c[:, :1]; z = z[np.abs(z).max(1) < 3]; r = 1 / np.sqrt((abs(1 + z @ B[:, 1:].T) ** 2).mean(1)); return np.round(np.c_[r, z[:, 0].real, z[:, 0].imag, z[:, 1].real, z[:, 1].imag] * 4096)
if A_ and A_[0] == 'search':
    seed, out, per, sec = int(A_[1]), A_[2], int(A_[3]), float(A_[4]); f = build(seed); r = np.random.default_rng(seed); Z = shapes(2000, seed); D = [fails(f, k, per, 959500000 + 10 * seed + i) for i, k in enumerate(KIND)]; s = {q: np.concatenate([d[0][q] for d in D]) for q in 'YKNRC'}; u = r.permutation(len(s['Y'])); s = cut(s, u); s4 = cut(s, slice(None, None, 4)); t0 = time.time(); z = FLAT.copy(); b = att(f, z, s).sum(); b0, b4, n = b, att(f, z, s4).sum(), 0
    while time.time() - t0 < sec:
        q = np.zeros((4, 12)); q[:, :5] = Z[r.integers(0, len(Z), 4)]; q[:, 5] = 4096 * r.uniform(0, 2, 4); q[:, 6:] = 4096 * r.normal(size=(4, 6)) * r.choice([0, .1, .25, .4], (4, 1)); y = z.copy(); m = r.random(4) < .3; m[r.integers(4)] = True; e = r.random(); j = slice(0, 5) if e < .35 else slice(5, 12) if e < .7 else slice(0, 12); y[m, j] = q[m, j]
        if r.random() < .3: y = z + r.normal(size=(4, 12)) * 400
        y = y.clip(-12000, 12000).round(); n += 1; v4 = att(f, y, s4).sum()
        if v4 < b4 - 1: continue
        v = att(f, y, s).sum()
        if v > b: b, b4, z = v, v4, y
    json.dump([z.tolist()], open(out, 'w')); print(f'{len(s["Y"])} failures of {3 * per}: {b0} -> {b} after {n} candidates; delivered +{100 * (b - b0) / 3 / per:.2f} points', flush=True)
if A_ and A_[0] == 'compare':
    f = build('cmp'); D = [fails(f, k, 5000, 959590000 + i) for i, k in enumerate(KIND + ('TDL-B100',))]
    for n, z in [('flat (letter)', [FLAT])] + [(Path(p).stem, json.load(open(p))) for p in A_[1:]]: v = [100 * (b + (1 - b) * att(f, z[0], s).mean()) for s, b in D]; print(f'{n:14s} simple {100 * np.mean([b for _, b in D]):.2f} with attempt {np.mean(v):.2f} per channel', np.round(v, 2).tolist(), flush=True)
if A_ and A_[0] == 'check': f, g = build('chk'), lib(); s, *_ = packets('TDL-C300', 800, 959580000); s = cut(s, slice(None)); o = split(go(s, g, 1)); print('flat starts = receiver of the letter:', np.array_equal(att(f, FLAT, s), o['ok'][:, 1]), 'simple', np.array_equal(att(f, FLAT, s, 0), o['ok'][:, 0]))
