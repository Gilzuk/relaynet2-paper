# Encoder portions adapted from redcap/rc.py and nb.py. See input/LICENSE.
import numpy as np
from pathlib import Path
HR=Path('input')
NB_, NPI, NEL, E1, ZC, INFO, NSYS, IT, TRY = 6, 12, 156, 36, 72, 544, 10, 20, 1; ND = NEL - NPI; EB = NB_ * ND * 2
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

A=120
KB=144

def crcmat():
    p = 0x1864CFB; r = []
    for i in range(A): v = 1 << (A - 1 - i + 24); [v := v ^ (p << (b - 24)) for b in range(A + 23, 23, -1) if v >> b & 1]; r.append([(v >> (23 - j)) & 1 for j in range(24)])
    return np.array(r)

CR=crcmat()
G3=(0o133,0o171,0o165)

def match():
    perm = [1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31, 0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30]; R = -(-KB // 32); d = R * 32 - KB; m = np.concatenate([-np.ones(d, int), np.arange(KB)]).reshape(R, 32)[:, perm].T.ravel(); w = np.concatenate([np.where(m >= 0, m + KB * i, -1) for i in range(3)]); w = w[w >= 0]; return np.array(w[:320])

RM=match()
CB=[sum((((2*j)&g).bit_count()%2)<<(2-i) for i,g in enumerate(G3)) for j in range(32)]
def encode(kind,n,rng):
    if kind=='rc':
        a=rng.integers(0,2,(n,528))
        c=np.c_[a,crc16(a)]
        w=ldpc(c)
        assert not check(w)
        return c,w.reshape(n,-1)[:,SENT]
    a=rng.integers(0,2,(n,120))
    c=np.c_[a,a@CR%2]
    b=np.stack([sum(np.roll(c,k,axis=1)*((g>>(6-k))&1) for k in range(7))%2 for g in G3],axis=1)
    return c,b.reshape(n,-1)[:,RM]
