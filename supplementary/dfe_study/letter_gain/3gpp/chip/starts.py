"""Search for stored starts (starts.h), NB-IoT. python starts.py search SEED OUT BLOCKS SECONDS; python starts.py compare FILES"""
import sys; A_ = sys.argv[1:]; sys.argv = ['x']; import json, time; from rx import *; import link
torch.set_num_threads(1); FLAT = np.tile(np.array([4096, 0, 0, 0, 0, 4096, 0, 0, 0, 0, 0, 0]), (4, 4, 1))
HOST_ = '''
static int ok_(const uint8_t*c){finish(first_round());int e=0;for(int i=0;i<144;i++)e+=bits[i]!=c[i];return !e;}
void set(const int16_t*z){memcpy(ZT,z,sizeof ZT);}
void base(int n,const int16_t*y,const uint8_t*k,const uint8_t*c,int32_t*o){for(int b=0;b<n;b++,y+=336,k+=8,c+=144){i32 m;simple((void*)y,k,&m);o[b]=ok_(c);}}
void one(int n,int att,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o){ATT=att;for(int b=0;b<n;b++,y+=336,k+=8,rn+=32,c+=144){i32 m;simple((void*)y,k,&m);joint_attempt((void*)y,k,n0[b],(void*)(rn+8*att));load(LL,&m);o[b]=ok_(c);}}
void go(int n,int na,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o){for(int b=0;b<n;b++,y+=336,k+=8,rn+=32,c+=144,o+=na){i32 m;simple((void*)y,k,&m);for(ATT=0;ATT<na;ATT++){joint_attempt((void*)y,k,n0[b],(void*)(rn+8*ATT));load(LL,&m);o[ATT]=ok_(c);}}}
'''
def build(tag, plain=False):
    O = HD / 'build_host'; O.mkdir(exist_ok=True); f, so = O / f'st{tag}.c', O / f'st{tag}.so'; f.write_text('#include <stdint.h>\n#include <string.h>\nstatic int16_t ZT[4][4][12];\n' + tables2() + ('static int32_t ATT;\n' if plain else '#define STARTS\n') + '#include "../rx.h"\n' + HOST_); subprocess.run(['gcc', '-O2', '-w', '-shared', '-fPIC', str(f), '-o', str(so)], check=True); return ctypes.CDLL(str(so))
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
def failures(f, kinds, n, seed):
    """blocks the simple stage does not decode, and its share"""
    out, sh = [], []
    for i, k in enumerate(kinds): s = signals(k, n, seed + i); s = {q: np.ascontiguousarray(v) for q, v in s.items()}; o = np.zeros(n, np.int32); f.base(n, P(s['Y']), P(s['K']), P(s['C']), P(o)); u = o == 0; out.append({q: np.ascontiguousarray(v[u]) for q, v in s.items()}); sh.append(o.mean())
    return out, sh
def attempts(f, z, s, na=4): z = np.ascontiguousarray(z.astype(np.int16)); f.set(P(z)); n = len(s['Y']); o = np.zeros((n, na), np.int32); f.go(n, na, P(s['Y']), P(s['K']), P(s['N']), P(s['R']), P(s['C']), P(o)); return o.astype(bool)
def shapes(n, seed):
    """shapes of simulated channels: least-squares level, slope, curvature; scaled to power 1 over the band"""
    kc = (np.arange(12) - 5.5) / 5.5; B = np.stack([np.ones(12), kc, 1.5 * kc ** 2 - .6], 1); g = torch.Generator().manual_seed(seed); h = np.concatenate([link.channel(k, n, g)[1].numpy() for k in ('EPA', 'ETU', 'robot0')]); c = h @ np.linalg.pinv(B).T; z = c[:, 1:] / c[:, :1]; m = np.abs(z).max(1) < 3; z = z[m]; r = 1 / np.sqrt((abs(1 + z @ B[:, 1:].T) ** 2).mean(1)); return np.round(np.c_[r, z[:, 0].real, z[:, 0].imag, z[:, 1].real, z[:, 1].imag] * 4096).astype(int)
def row(f, z, a, s): z = np.ascontiguousarray(z.astype(np.int16)); f.set(P(z)); n = len(s['Y']); o = np.zeros(n, np.int32); f.one(n, a, P(s['Y']), P(s['K']), P(s['N']), P(s['R']), P(s['C']), P(o)); return o > 0
def genie():
    """joint attempt started from the true channels: is the block decodable at all?"""
    O = HD / 'build_host'; so = O / f'gen{A_[1]}.so'; f = O / f'gen{A_[1]}.c'; f.write_text('#include <stdint.h>\n#include <string.h>\nstatic int16_t ZT[4][4][12];static int32_t G[6][2],BT[6][2],ATT;static void warm_start(int p,int32_t(*th)[2]){memcpy(th,G,sizeof G);}\n#define W_INIT 1\n' + tables2() + '#include "../rx.h"\n' + HOST_.replace('void go(int n,int na,', 'void go(int n,const int32_t*tr,int na,').replace('for(ATT=0;', 'memcpy(G,tr+12*b,sizeof G);for(ATT=0;')); subprocess.run(['gcc', '-O2', '-w', '-shared', '-fPIC', str(f), '-o', str(so)], check=True); return ctypes.CDLL(str(so))
def known(f, L, k, n, seed):
    """blocks the simple stage misses, with the outcome of the start from the true channels -> blocks, outcome, share of the simple stage"""
    kc = (np.arange(12) - 5.5) / 5.5; B = np.linalg.pinv(np.stack([np.ones(12), kc, 1.5 * kc ** 2 - .6], 1)); keep = []; oc = link.channel; link.channel = lambda *a: (keep.append(oc(*a)), keep[-1])[1]; g = torch.Generator().manual_seed(seed); snr, sir = 5 + 20 * torch.rand(n, generator=g), -3 + 18 * torch.rand(n, generator=g); c, x, y, *_ = link.blocks3(k, n, snr, sir, g); link.channel = oc; Y, N = quant(y, 10 ** (-snr / 10)); p = (y.abs() ** 2).mean(1).sqrt().numpy()[:, None]
    t = np.concatenate([keep[0][0].numpy() / p @ B.T, keep[0][1].numpy() * 10 ** (-sir.numpy()[:, None] / 20) / p @ B.T], 1); t = np.round(np.stack([t.real, t.imag], -1) * 65536).clip(-262143, 262143).astype(np.int32); s = dict(Y=Y, K=x[:, :8].numpy().astype(np.uint8).copy(), N=N, R=np.round(np.random.default_rng(seed).normal(size=(n, 4, 4, 2)) / 2 ** .5 * 4096).astype(np.int16), C=c.numpy().astype(np.uint8).copy()); s = {q: np.ascontiguousarray(v) for q, v in s.items()}
    b = np.zeros(n, np.int32); f.base(n, P(s['Y']), P(s['K']), P(s['C']), P(b)); u = b == 0; s = {q: np.ascontiguousarray(v[u]) for q, v in s.items()}; t = np.ascontiguousarray(t[u]); o = np.zeros((u.sum(), 1), np.int32); L.go(len(o), P(t), 1, P(s['Y']), P(s['K']), P(s['N']), P(s['R']), P(s['C']), P(o)); return s, o[:, 0] > 0, 1 - u.mean()
if __name__ == '__main__' and A_[0] == 'search':
    seed, out, per, sec = int(A_[1]), A_[2], int(A_[3]), float(A_[4]); f, L = build(seed), genie(); r = np.random.default_rng(seed); Z = shapes(3000, seed); D = [known(f, L, k, per, 958000000 + 10 * seed + i) for i, k in enumerate(('EPA', 'ETU', 'robot0'))]; print('simple', [round(q, 4) for *_, q in D], 'decodable', [round(q + (1 - q) * o.mean(), 4) for _, o, q in D], flush=True)
    s = {q: np.concatenate([d[0][q] for d in D]) for q in 'YKNRC'}; left = np.concatenate([d[1] for d in D]); total = 3 * per; z = FLAT.copy(); got = 0; cut = lambda m: {q: np.ascontiguousarray(v[m]) for q, v in s.items()}
    def draw(): q = np.zeros((4, 12)); q[:, :5] = Z[r.integers(0, len(Z), 4)]; q[:, 5] = 4096 * r.uniform(0, 2, 4); q[:, 6:] = 4096 * r.normal(size=(4, 6)) * r.choice([0, .1, .25, .4], (4, 1)); return q
    for a, w in enumerate((.4, .2, .2, .2)):                                                          # attempt after attempt, on the decodable blocks still missed
        x = cut(left); t0 = time.time(); x4 = {q: np.ascontiguousarray(v[::4]) for q, v in x.items()}; b = row(f, z, a, x).sum(); b4 = row(f, z, a, x4).sum(); b0 = b; n = 0
        while time.time() - t0 < sec * w:
            y = z.copy(); q = draw(); m = r.random(4) < .3; m[r.integers(4)] = True; e = r.random(); j = slice(0, 5) if e < .35 else slice(5, 12) if e < .7 else slice(0, 12); y[a][m, j] = q[m, j]
            if r.random() < .3: y[a] = z[a] + r.normal(size=(4, 12)) * 400
            y = y.clip(-12000, 12000).round(); n += 1
            if row(f, y, a, x4).sum() < b4 - 2: continue
            v = row(f, y, a, x).sum()
            if v > b: b, z = v, y; b4 = row(f, z, a, x4).sum()
        left[np.flatnonzero(left)[row(f, z, a, x)]] = False; got += b; print(f'attempt {a + 1}: {len(x["Y"])} blocks, start {b0} -> {b} after {n} candidates; share found {got / total:.4f}, still missed {left.sum() / total:.4f}', flush=True)
    json.dump(z.tolist(), open(out, 'w'))
if __name__ == '__main__' and A_[0] == 'compare':
    f = build('cmp'); D, sh = failures(f, ('EPA', 'ETU', 'robot0'), 8000, 958900000); T = {'flat (letter)': FLAT}; T |= {Path(p).stem: np.array(json.load(open(p))) for p in A_[1:]};
    for n, z in T.items(): v = [(attempts(f, z, s), q) for s, q in zip(D, sh)]; print(f'{n:16s} delivered after 0-4 attempts', np.round([100 * np.mean([q + (1 - q) * o[:, :a].any(1).mean() if a else q for o, q in v]) for a in range(5)], 2), 'four attempts per channel', [round(100 * (q + (1 - q) * o.any(1).mean()), 2) for o, q in v], flush=True)
if __name__ == '__main__' and A_[0] == 'check':
    f, g = build('ca'), build('cb', True); D, _ = failures(f, ('EPA', 'ETU'), 2500, 958950000); print('flat stored starts = receiver of the letter, every attempt of every block:', all(np.array_equal(attempts(f, FLAT, s), attempts(g, FLAT, s)) for s in D), [len(s['Y']) for s in D])
