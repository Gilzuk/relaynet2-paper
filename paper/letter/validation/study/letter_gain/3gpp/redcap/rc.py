"""RedCap downlink packet (5G NR PDSCH, one antenna, one unknown co-channel cell): 6 resource blocks of 12 x 14 at 15 kHz, two DMRS symbols (every second subcarrier known, the others empty), 864 QPSK elements, 528 data bits + CRC 16, LDPC base graph 2 (lifting size 72, set 4), rate matching and bit interleaving of TS 38.212, redundancy version 0.
Channels: TDL-A30, TDL-B100, TDL-C300 (TR 38.901 / TS 38.101-4; tables from the Sionna package), static in the packet; robot route as in ../link.py, 1.08 MHz slices. One tap per subcarrier; cells aligned.
python rc.py OUT SEED PACKETS CHANNEL [SNR SIR]"""
import sys, json, ctypes, subprocess, time, math; from pathlib import Path; HR = Path(__file__).resolve().parent; _a = sys.argv; sys.argv = ['x']; sys.path[:0] = [str(HR.parent), str(HR.parent / 'chip')]; import link; from joint_check import arr, q_, X16, Z16; import numpy as np, torch; sys.argv = _a
NB_, NPI, NEL, E1, ZC, INFO, NSYS, IT, TRY = 6, 12, 156, 36, 72, 544, 10, 20, 1; ND = NEL - NPI; EB = NB_ * ND * 2; Q = link.Q; cn = link.cn
BG = np.loadtxt(HR / 'bg2_set4.csv', delimiter=',', skiprows=1, dtype=int); FI0, FI1 = INFO, NSYS * ZC; NROW = -(-(EB - (FI0 - 2 * ZC)) // ZC); NCOL = NSYS + NROW; BG = BG[(BG[:, 0] < NROW)]; BG[:, 2] %= ZC; NEDGE = len(BG)
def crc16(a):
    r = np.zeros((len(a), 16), int)
    for i in range(a.shape[1]): f = r[:, 0] ^ a[:, i]; r = np.roll(r, -1, 1); r[:, 15] = 0; r[:, [3, 10, 15]] ^= f[:, None]                                 # x^16 + x^12 + x^5 + 1
    return r
def ldpc(c):
    """systematic encoding by the double-diagonal part (rows 0 to 3), then the extension -> all columns"""
    n = len(c); w = np.zeros((n, NCOL, ZC), int); w[:, :NSYS] = np.concatenate([c, np.zeros((n, FI1 - FI0), int)], 1).reshape(n, NSYS, ZC); rot = lambda v, s: np.roll(v, -s, -1); s = np.zeros((n, NROW, ZC), int); sh = {(a, b): v for a, b, v in BG}
    for (r, k), v in sh.items():
        if k < NSYS: s[:, r] ^= rot(w[:, k], v)
    a = s[:, 0] ^ s[:, 1] ^ s[:, 2] ^ s[:, 3]; o = [sh[r, NSYS] for r in range(4) if (r, NSYS) in sh]; x = max(set(o), key=o.count) if len(o) == 1 else [v for v in set(o) if o.count(v) % 2][0]; w[:, NSYS] = np.roll(a, x, -1)
    for _ in range(3):                                                                              # the remaining three columns follow one from the other
        for r in range(4):
            un = [k for (rr, k) in sh if rr == r and k > NSYS and k < NSYS + 4 and not done_(k)]
            if len(un) == 1: k = un[0]; t = s[:, r].copy(); [t.__ixor__(rot(w[:, j], v)) for (rr, j), v in sh.items() if rr == r and j >= NSYS and j != k]; w[:, k] = np.roll(t, sh[r, k], -1); DONE.add(k)
    DONE.clear()
    for r in range(4, NROW): t = s[:, r].copy(); [t.__ixor__(rot(w[:, j], v)) for (rr, j), v in sh.items() if rr == r and NSYS <= j < NSYS + 4]; w[:, NSYS + r] = np.roll(t, sh[r, NSYS + r], -1)
    return w
DONE = set(); done_ = lambda k: k in DONE
def check(w): s = np.zeros((len(w), NROW, ZC), int); [s[:, r].__ixor__(np.roll(w[:, k], -v, -1)) for r, k, v in BG]; return s.any()
SENT = np.concatenate([np.arange(2 * ZC, FI0), np.arange(FI1, NCOL * ZC)])[:EB]                                                                # rate matching: the first two columns and the filler bits are not sent
_sym = [l for l in range(14) if l not in (2, 11)]; _re = np.array([(l, k) for l in _sym for k in range(12 * NB_)]); _pm = np.random.default_rng(1).permutation(ND)
SCI = np.r_[np.arange(0, 12, 2), np.arange(0, 12, 2), np.tile(np.arange(12), 12)[_pm]]; REI = np.stack([np.flatnonzero(_re[:, 1] // 12 == b)[_pm] for b in range(NB_)])   # element order of a resource block: 12 known, then data in a fixed random order; REI: index of the data element in the packet
POS = np.stack([np.stack([SENT[REI[b]], SENT[EB // 2 + REI[b]]], 1).ravel() for b in range(NB_)])                                       # bit interleaver: element j carries bits j and E/2 + j
KA = (SCI - 5.5) / 5.5; BA = np.stack([np.ones(NEL), KA, 1.5 * KA ** 2 - .6], 1)
def tables():
    B = BA[:NPI]; kc = (np.arange(12) - 5.5) / 5.5; bas = np.stack([np.ones(12), kc, 1.5 * kc ** 2 - .6], 1); A = lambda e: BA[:e].T @ BA[:e] / e * 2 ** 24; ph = [math.pi / 2 * ((p % 2) * .5 + .12 + .25 * (p // 2 % 2)) for p in range(4)]; c = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}; z = (X16.conj() * Z16).numpy().round().astype(complex)
    return (arr('PIN', 'int16_t', q_(np.linalg.solve(B.T @ B + np.diag([0., 1., 8.]), B.T) / 2 ** .5, 4096)) + arr('BAS', 'int16_t', q_(bas, 4096)) + arr('BB', 'int16_t', q_(bas[:, :, None] * bas[:, None], 4096)) + arr('SCI', 'uint8_t', SCI) + arr('A32', 'int32_t', q_(A(E1), 1)) + arr('A168', 'int32_t', q_(A(NEL), 1)) + arr('LAMQ', 'int32_t', q_(link.LAM, 256)) + arr('EXPT', 'int16_t', q_(np.exp(-(np.arange(130) + .5) / 16), 4096))
        + arr('PH', 'int16_t', q_([[math.cos(a), math.sin(a)] for a in ph], 4096)) + arr('CM', 'uint8_t', [c[int(v.real), int(v.imag)] for v in z]) + f'#define NB_ {NB_}\n#define ZC {ZC}\n#define NROW {NROW}\n#define NCOL {NCOL}\n#define NEDGE {NEDGE}\n#define FI0 {FI0}\n#define FI1 {FI1}\n#define IT {IT}\n#define TRY {TRY}\n' + arr('RP_', 'uint16_t', np.searchsorted(BG[:, 0], np.arange(NROW + 1))) + arr('EC', 'uint8_t', BG[:, 1]) + arr('ES', 'uint8_t', BG[:, 2]) + arr('POS', 'uint16_t', POS))
# per packet: ok, iterations, failed checks of 20 iterations, weak share for the simple stage and TRY attempts (each new search replaces a resource block only if it fits better); per block 3 + TRY * (fit, power, power of the other cell, taken)
HOST = '''
#define W ((1+TRY)*(3+IT)+NB_*(3+4*TRY))
int width(void){return W;}
void go(int n,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o,int mode){for(int a=0;a<n;a++,y+=NB_*NEL*2,k+=NB_*NPI,n0+=NB_,rn+=TRY*NB_*8,c+=FI0,o+=W){int it;i32*f=o+(1+TRY)*(3+IT),best[NB_];
 for(int b=0;b<NB_;b++){simple(b,(void*)(y+b*NEL*2),k+b*NPI,n0[b],f+b*(3+4*TRY));best[b]=0x7FFFFFFF;}
 for(int t=0;t<=TRY;t++){if(t)for(int b=0;b<NB_;b++){joint_attempt((void*)(y+b*NEL*2),k+b*NPI,n0[b],(void*)(rn+((t-1)*NB_+b)*8));uint32_t pw=0;for(int i=NPI;i<NEL;i++){int u=y[(b*NEL+i)*2],v=y[(b*NEL+i)*2+1];pw+=(uint32_t)(u*u+v*v)>>8;}
   i32 r=(i32)pw+2*RES;if(r<1)r=1;uint32_t h=0,g=0;for(int s=0;s<12;s++){h+=(uint32_t)(HT[s][0]*HT[s][0]+HT[s][1]*HT[s][1])>>6;g+=(uint32_t)(GT[s][0]*GT[s][0]+GT[s][1]*GT[s][1])>>6;}i32*u=f+b*(3+4*TRY)+3+4*(t-1);u[0]=lg(r);u[1]=lg(h);u[2]=lg(g);u[3]=r<best[b];
   if(r<best[b]||mode){best[b]=r;i32 v=(r/ND)<<4;put(b,LL,v>n0[b]?v:n0[b]);}}
  i32*s=o+t*(3+IT);s[2]=load();s[0]=decode(c,&it,s+3);s[1]=it;}}}
'''
def lib(*fl):
    O = HR / 'build_host'; O.mkdir(exist_ok=True); s = O / f'rc{len(fl)}.so'; f = O / f'rc{len(fl)}.c'
    if not s.exists() or s.stat().st_mtime < max(p.stat().st_mtime for p in (HR / 'rc.h', HR.parent / 'chip/joint.h', Path(__file__))): f.write_text('#include <stdint.h>\n' + tables() + '#include "../rc.h"\n' + HOST); subprocess.run(['gcc', '-O2', '-w', '-shared', '-fPIC', *fl, str(f), '-o', str(s)], check=True)
    return ctypes.CDLL(str(s))
TDL = json.load(open(HR / 'tdl.json')); FR = np.arange(12 * NB_) * 15e3
def channel(kind, n, g):
    if kind.startswith('robot'):
        if link.ROBOT is None: link.ROBOT = link.robot()
        a = torch.randint(0, 100, (n,), generator=g); b = (a + torch.randint(1, 100, (n,), generator=g)) % 100; r = []
        for q in (a, b): f = 60 + 880 * torch.rand(n, 1, generator=g) + torch.arange(12 * NB_) * 15e3 / (50e6 / 1024); i = f.long(); w = f - i; q = q[:, None] + 100 * int(kind[-1]); r.append((link.ROBOT[q, i] * (1 - w) + link.ROBOT[q, i + 1] * w) * torch.polar(torch.ones(n, 1), 2 * math.pi * torch.rand(n, 1, generator=g)))
        return [v.numpy() for v in r]
    d, p = np.array(TDL[kind]['delays']) * 1e-9, 10 ** (np.array(TDL[kind]['powers']) / 10); p = p / p.sum(); E = np.exp(-2j * np.pi * d[:, None] * FR); return [(cn(g, n, len(p)).numpy() * p ** .5) @ E for _ in range(2)]
def packets(kind, n, seed, snr=None, sir=None):
    g = torch.Generator().manual_seed(seed); r = np.random.default_rng(seed); snr = r.uniform(0, 20, n) if snr is None else np.full(n, float(snr)); sir = r.uniform(-3, 15, n) if sir is None else np.full(n, float(sir)); a = r.integers(0, 2, (n, INFO - 16)); c = np.c_[a, crc16(a)]; w = ldpc(c).reshape(n, -1); d = 2 * w[:, POS[:, ::2]] + w[:, POS[:, 1::2]]; k = r.integers(0, 4, (n, NB_, NPI)); x = np.concatenate([k, d], 2); qq = Q.numpy(); h, u = channel(kind, n, g); ix = np.arange(NB_)[:, None] * 12 + SCI
    y = h[:, ix] * qq[x] + u[:, ix] * 10 ** (-sir[:, None, None] / 20) * qq[r.integers(0, 4, x.shape)] + 10 ** (-snr[:, None, None] / 20) * (r.normal(size=x.shape) + 1j * r.normal(size=x.shape)) / 2 ** .5; p = (abs(y) ** 2).mean(2, keepdims=True); z = np.stack([(y / p ** .5).real, (y / p ** .5).imag], -1).clip(-7.9, 7.9)
    return dict(Y=q_(z, 4096).astype(np.int16), K=k.astype(np.uint8), N=np.maximum(q_(10 ** (-snr[:, None] / 10) / p[:, :, 0], 2 ** 20), 200).astype(np.int32), R=np.round(r.normal(size=(n, TRY, NB_, 4, 2)) / 2 ** .5 * 4096).astype(np.int16), C=c.astype(np.uint8)), snr, sir, w
def go(s, f, mode=0): n = len(s['Y']); o = np.zeros((n, f.width()), np.int32); P = lambda a: a.ctypes.data_as(ctypes.c_void_p); f.go(n, *(P(np.ascontiguousarray(s[k])) for k in 'YKNRC'), P(o), mode); return o
def split(o): m = (1 + TRY) * (3 + IT); h = o[:, :m].reshape(-1, 1 + TRY, 3 + IT); b = o[:, m:].reshape(-1, NB_, 3 + 4 * TRY); return dict(ok=h[:, :, 0].astype(bool), it=h[:, :, 1], weak=h[:, :, 2], bad=h[:, :, 3:], b0=b[:, :, :3], bt=b[:, :, 3:].reshape(-1, NB_, TRY, 4))
if __name__ == '__main__':
    torch.set_num_threads(1); out, seed, n, kind = _a[1], int(_a[2]), int(_a[3]), _a[4]; P = [float(v) for v in _a[5:7]]; f = lib(); t0 = time.time(); np.savez_compressed(out, o=np.concatenate([go(packets(kind, min(500, n), seed * 1000 + i, *P)[0], f) for i in range(max(1, n // 500))])); print(out, n, round(time.time() - t0), 's', flush=True)

