"""NB-IoT receiver with a memory of the channels (mem.h): sequences of blocks, training log, closed loop. Used by mem_test.py.
Sequences: T blocks of one device, SNR (5 to 25 dB) and SIR (-3 to 15 dB) fixed; EPA, ETU, EVA with Jakes fading of both cells (exact J0 correlation per tap), constant within a block; phases of both cells random in every block (no phase tracking assumed); new noise, data and symbols of the other cell."""
from rx import *; import link, rx_sel as R, selector, pandas as pd; from scipy.special import j0
T = 40; LO = -2 ** 31; NI = (12, 12, 6, 13, 13, 11)
def jakes(kind, m, fd, ms, g):
    """fd (Hz) and ms (between blocks) per sequence -> two (m T, 12) responses"""
    d, p = np.array(link.PDP[kind][0]) * 1e-9, 10 ** (np.array(link.PDP[kind][1]) / 10); p = p / p.sum(); E = np.exp(-2j * np.pi * d[:, None] * np.arange(12) * 15e3); t = np.arange(T); x = 2 * np.pi * np.asarray(fd) * np.asarray(ms) * 1e-3; w, V = np.linalg.eigh(j0(x[:, None, None] * abs(t[:, None] - t))); L = V * np.sqrt(np.maximum(w, 0))[:, None]
    return [torch.tensor(((np.einsum('mij,mjl->mil', L, link.cn(g, m, T, len(p)).numpy()) * p ** .5) @ E).reshape(m * T, 12)).to(torch.complex64) * torch.polar(torch.ones(m * T, 1), 2 * math.pi * torch.rand(m * T, 1, generator=g)) for _ in range(2)]
def sequences(kind, m, seed, fd, ms):
    g = torch.Generator().manual_seed(seed); fd, ms = np.broadcast_to(fd, m), np.broadcast_to(ms, m).round().astype(int); ch = jakes(kind, m, fd, ms, g); old = link.channel; link.channel = lambda *a: ch; snr, sir = ((a + 5 * b * torch.rand(m, generator=g)).repeat_interleave(T) for a, b in ((5, 4), (-3, 3.6))); n = m * T
    c, x, y, *_ = link.blocks3(kind, n, snr, sir, g); link.channel = old; Y, N = quant(y, 10 ** (-snr / 10)); amp = np.maximum((y.abs() ** 2).mean(1).sqrt().numpy() * 4096, 1).astype(np.int32)
    return dict(Y=Y, K=x[:, :NP].numpy().astype(np.uint8).copy(), N=N, R=np.round(np.random.default_rng(seed).normal(size=(n, 4, 4, 2)) / 2 ** .5 * 4096).astype(np.int16), C=c.numpy().astype(np.uint8).copy(), A=amp, G=np.repeat(ms, T).astype(np.int32), snr=snr.numpy(), sir=sir.numpy())
LOG = '''
static int all_(const uint8_t*c,i32*f){i32*p=first_round();peek(p,f);finish(p);int e=0;for(int i=0;i<144;i++)e+=bits[i]!=c[i];return !e;}
/* 78 numbers per block: features and outcome of the simple stage (8 + 4 memory + 5 + 1), of the attempt from memory and of four from zero (6 + 5 + 1 each). Memory: what a receiver keeps that searches after every failure, from memory first */
void go(int s,int T,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,const int32_t*amp,const int32_t*gap,int32_t*o){for(int q=0;q<s;q++){HAVE=0;for(int t=0;t<T;t++,y+=336,k+=8,n0++,rn+=32,c+=144,amp++,gap++,o+=78){
 i32 m,sv[5][6][2];AGE+=*gap;WARM=0;uint32_t S=simple((void*)y,k,&m);feat1((void*)y,S,m,*n0,o);recall(*amp,o+8);o[17]=all_(c,o+12);int have=HAVE;
 for(int a=0;a<5;a++){i32*r=o+18+12*a;if(!a&&!have)continue;WARM=!a;joint_attempt((void*)y,k,*n0,(void*)(rn+8*(a?a-1:0)));WARM=0;memcpy(sv[a],BT,sizeof BT);load(LL,&m);feat2(m,r);r[11]=all_(c,r+6);}
 if(!o[17])for(int a=!have;a<4+!have;a++)if(o[18+12*a+11]){memcpy(BT,sv[a],sizeof BT);keep(*amp);break;}}}}
'''
LOOP = '''
void loop(int mem,int s,int T,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,const int32_t*amp,const int32_t*gap,int32_t*o){for(int q=0;q<s;q++){HAVE=0;for(int t=0;t<T;t++,y+=336,k+=8,n0++,rn+=32,c+=144,amp++,gap++,o+=7){
 NJ=0;int p[4]={0};if(!mem)HAVE=0;o[5]=HAVE;o[0]=receive_mem((void*)y,k,*n0,(void*)rn,c,*amp,*gap,p);o[1]=p[0];o[2]=p[1];o[3]=p[2];o[4]=p[3];o[6]=NJ;}}}
'''
def weights(o, t):
    H = max(o['H'], 1); return f"#define SELECTOR\n#define HID {H}\n#define TANH {int(o['H'] > 0)}\n" + arr('W1', 'int16_t', o['W1']) + arr('B1', 'int32_t', o['B1']) + arr('W2', 'int16_t', o['W2']) + arr('B2', 'int32_t', o['B2']) + arr('TH', 'int32_t', [max(int(v), LO + 1) for v in t]) + arr('TAB', 'int16_t', q_(np.tanh(np.arange(130) / 32), 4096))
def build_(tag, src):
    O = HD / 'build_host'; O.mkdir(exist_ok=True); f, so = O / f'{tag}.c', O / f'{tag}.so'; f.write_text('#include <stdint.h>\n#include <string.h>\n' + src); subprocess.run(['gcc', '-O2', '-w', '-shared', '-fPIC', str(f), '-o', str(so)], check=True); return ctypes.CDLL(str(so))
_p = lambda a: np.ascontiguousarray(a).ctypes.data_as(ctypes.c_void_p)
def log(s, f): n = len(s['Y']); o = np.zeros((n, 78), np.int32); a = [np.ascontiguousarray(s[k]) for k in 'YKNRCAG']; f.go(n // T, T, *map(_p, a), _p(o)); return o
def loop(s, f, mem=1): n = len(s['Y']); o = np.zeros((n, 7), np.int32); a = [np.ascontiguousarray(s[k]) for k in 'YKNRCAG']; f.loop(mem, n // T, T, *map(_p, a), _p(o)); return o
def loglib(tag=''): return build_('mem_log' + tag, tables2() + '#include "../mem.h"\n' + LOG)
def looplib(tag, o, t): return build_('mem_' + tag, tables2() + weights(o, t) + 'static int NJ;\n#define TICK(p) if((p)==2)NJ++;                    /* counts the judgements */\n#define TOCK(p)\n#include "../mem.h"\n' + LOOP)
def mixed(kind, m, seed):
    """training mixture: 0.5 to 7 Hz, 20 to 1000 ms between blocks, both logarithmically uniform per sequence"""
    r = np.random.default_rng(seed + 5); return sequences(kind, m, seed, np.exp(r.uniform(np.log(.5), np.log(7), m)), np.exp(r.uniform(np.log(20), np.log(1000), m)))
def unpack(o): a = o[:, 18:].reshape(-1, 5, 12); return dict(f1=o[:, :12], fd0=o[:, 12:17], ok0=o[:, 17] == 1, have=o[:, 8] > 0, f2=a[:, :, :6], fd=a[:, :, 6:11], ok=a[:, :, 11] == 1)
def inputs(d):
    p = lambda X: np.concatenate([X, np.zeros((*X.shape[:-1], 13 - X.shape[-1]), X.dtype)], -1); f = d['f1']; r = np.repeat(f[:, None, :7], 5, 1); return [p(f), p(f), p(d['f2']), p(np.concatenate([r, d['f2']], 2)), p(np.c_[f[:, :8], d['fd0']]), p(np.concatenate([d['f2'], d['fd']], 2))]
def train(d, H, seed=0, steps=None):
    X, ok, h = inputs(d), d['ok'], d['have']; four = np.where(h[:, None], ok[:, :4], ok[:, 1:]); live = np.c_[h, np.ones((len(h), 4), bool)]; later = np.stack([ok[:, i + 1:4 + (i > 0)].any(1) for i in range(4)] + [np.zeros(len(h), bool)], 1); use = live & ~ok; use[:, 4] = False
    o = dict(H=H, W1=[], B1=[], W2=[], B2=[])
    for (x, y), ni in zip([(X[0], d['ok0']), (X[1], four.any(1)), (X[2][live], ok[live]), (X[3][use], later[use]), (X[4], d['ok0']), (X[5][live], ok[live])], NI):          # as in rx_sel.py
        x = x[:, :ni].astype(np.float32); m, s = x.mean(0), x.std(0) + 1e-6; f = selector.fit(x, y, H, seed, steps or (10000 if H else 4000)); L = [l for l in (f.net if H else [f.net]) if hasattr(l, 'weight')]; w = L[0].weight.detach().numpy() / s; b = L[0].bias.detach().numpy() - w @ m; q = np.clip(np.round(w * 65536), -32767, 32767); q = np.concatenate([q, np.zeros((len(q), 13 - ni))], 1); o['W1'].append(q); o['B1'].append(np.round(b * 65536 + ((w * 65536)[:, :ni] - q[:, :ni]) @ m))
        o['W2'].append(np.clip(np.round(L[1].weight.detach().numpy()[0] * 4096), -32767, 32767) if H else np.zeros(1)); o['B2'].append(np.round(L[1].bias.item() * 4096 * 4096) if H else 0)
    return {k: v if k == 'H' else np.array(v).astype(np.int64) for k, v in o.items()}
def scores(o, d): return [R.judge(o, i, x) for i, x in enumerate(inputs(d))]
def run(s, d, t):
    """follows receive_mem() on a training log -> correct, first rounds, full decodings, attempts, judgements"""
    n = len(d['have']); I = np.arange(n); f = s[0] >= t[0]; full = f & (s[4] >= t[4]); good = full & d['ok0']; r1, r3, at, ju = f.astype(int), full.astype(int), np.zeros(n, int), 1 + f; ju = ju + ~good; live = ~good & (s[1] >= t[1]); w = d['have']
    for i in range(4):
        a = i + 1 - w; at += live; ju += live; rd = live & (s[2][I, a] >= t[2]); r1 += rd; ju += rd; fl = rd & (s[5][I, a] >= t[5]); r3 += fl; q = fl & d['ok'][I, a]; good = good | q; live = live & ~q
        if i < 3: ju += live; live = live & (s[3][I, a] >= t[3])
    return good, r1, r3, at, ju
def cost(r, C, mem=1): g, r1, r3, at, ju = r; return C[0] + C[1] + mem * C[8] + ju * C[2] + r1 * (C[3] + C[4]) + r3 * C[5] + at * (C[6] + C[7])
def tune(o, d, C, mu=60e6):
    """thresholds of the least mean cycles + mu x lost blocks: coordinate search over quantiles, from two starts"""
    s = scores(o, d); q = np.r_[.001, .002, .004, .007, .01, .015, .02, .03, .04, .05, .065, .08, .1, .12, .14, .16, .18, .2, .225, .25, .275, .3, .33, .36, .4, .45, .5, .6]; G = [np.r_[LO, np.quantile(v, q).astype(np.int64)] for v in s]; f = lambda u: (lambda r: cost(r, C).mean() + mu * (1 - r[0].mean()))(run(s, d, u)); res = []
    for t in ([LO] * 6, [int(np.quantile(v, .05)) for v in s]):
        b = f(t)
        while True:
            b0 = b
            for i in range(6):
                for g in G[i]:
                    u = t[:i] + [int(g)] + t[i + 1:]; w = f(u)
                    if w < b - 1e-6: b, t = w, u
            if b > b0 * .9999: break
        res.append((b, t))
    return min(res)[1]
