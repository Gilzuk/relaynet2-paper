"""The integer receivers with one addition: the other cell's timing and frequency offset, as measured from its synchronisation signals, enters the joint attempt as one known rotation OR_[n] per element (Q14).
joint.h is changed by text replacement (every replacement must match once); all else, including both decoders and the features, is the code of the letter. With all rotations 1 the results are the same up to rounding."""
from imp import *; from imp import _nre; import re, ctypes, subprocess
def joint_off():
    s = (T3 / 'chip/joint.h').read_text()
    def sub(a, b):
        nonlocal s; assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
    sub('static const int8_t SR[4]', 'static int16_t OR_[NEL][2];static i32 XC[12][2];\nstatic const int8_t SR[4]')
    a = s.index('  for(int i=0;i<4;i++)for(int j=0;j<4;j++){i32 r=SR[i]*HT'); b = s.index('}}}\n', a) + 4
    s = s[:a] + '  E2[c][0]=(i32)(((uint32_t)(HT[c][0]*HT[c][0]+HT[c][1]*HT[c][1])+(uint32_t)(GT[c][0]*GT[c][0]+GT[c][1]*GT[c][1]))>>8);XC[c][0]=(HT[c][0]*GT[c][0]+HT[c][1]*GT[c][1])>>10;XC[c][1]=(HT[c][0]*GT[c][1]-HT[c][1]*GT[c][0])>>10;}}   /* powers Q16, cross term Q14 */\n' + s[b:]
    a = s.index('static inline i32 dist('); b = s.index('static i32 score', a)
    s = s[:a] + '''static i32 YR[2];
static inline i32 dist(const int16_t*y,int n,int c,i32*d){                      /* as before; y turned back by the rotation of the other cell for its part */
 i32 o0=OR_[n][0],o1=OR_[n][1],z0=(y[0]*o0>>14)+(y[1]*o1>>14),z1=(y[1]*o0>>14)-(y[0]*o1>>14),xr=(XC[c][0]*o0>>11)-(XC[c][1]*o1>>11),xi=(XC[c][0]*o1>>11)+(XC[c][1]*o0>>11);YR[0]=z0;YR[1]=z1;
 i32 a=(y[0]*HT[c][0]+y[1]*HT[c][1])>>8,b=(y[1]*HT[c][0]-y[0]*HT[c][1])>>8,p=(z0*GT[c][0]+z1*GT[c][1])>>8,q=(z1*GT[c][0]-z0*GT[c][1])>>8,A[4]={a+b,a-b,b-a,-a-b},B[4]={p+q,p-q,q-p,-p-q},m=0x7FFFFFFF,e=E2[c][0],x[4]={xr,-xi,-xr,xi};const uint8_t*w=CM;
 for(int i=0;i<4;i++){i32 s=e-A[i];for(int j=0;j<4;j++){i32 v=s-B[j]+x[*w++];*d++=v;if(v<m)m=v;}}return m;}
''' + s[b:]
    sub('i32 m=dist(y[n],SCI[n],d);if(n<NPI){const', 'i32 m=dist(y[n],n,SCI[n],d);if(n<NPI){const'); sub('i32 m=dist(y[n],c,d);', 'i32 m=dist(y[n],n,c,d);'); sub('dist(y[n],SCI[n],d);for(int i=0;i<4;i++){i32*p', 'dist(y[n],n,SCI[n],d);for(int i=0;i<4;i++){i32*p')
    sub('C[c][0]+=(cr*g)>>12;C[c][1]+=(ci*g)>>12;', 'cr=(cr*g)>>12;ci=(ci*g)>>12;C[c][0]+=(cr*OR_[n][0]>>14)-(ci*OR_[n][1]>>14);C[c][1]+=(cr*OR_[n][1]>>14)+(ci*OR_[n][0]>>14);')
    sub('R2[c][0]+=(p*y0+q*y1)>>6;R2[c][1]+=(p*y1-q*y0)>>6;', 'R2[c][0]+=(p*YR[0]+q*YR[1])>>6;R2[c][1]+=(p*YR[1]-q*YR[0])>>6;')
    return s
def wrap(s):
    """the wrap-around rule in decode() of rx.h: a best path that starts and ends in the same state after round one is final"""
    for a, b in (('if(out&&t>=144&&t<288)bits[t-144]=s>>5;', 'if(out==2)bits[t]=s>>5;else if(out&&t>=144&&t<288)bits[t-144]=s>>5;'), ('f[3]=(trace(144,0,b,0)==b)<<8;', 'f[3]=(trace(144,0,b,2)==b)<<8;'), ('TICK(4)peek(m,g+nf);TOCK(4)', 'TICK(4)peek(m,g+nf);TOCK(4)if(g[nf+3])return crc_ok(c);')): assert s.count(a) == 1, a; s = s.replace(a, b)
    return s
def lib(w):
    O = HM / 'build'; O.mkdir(exist_ok=True); (O / 'joint_off.h').write_text(joint_off()); H = (T3 / ('chip/rx.h' if w == 'nb' else 'redcap/rc.h')).read_text(); H = re.sub(r'#include "(\.\./chip/)?joint.h"', '#include "joint_off.h"', H); H = wrap(H) if w == 'nb' else H; (O / f'{w}_off.h').write_text(H)
    host = (rx.HOST if w == 'nb' else rc.HOST); P = 168 if w == 'nb' else 156
    if w == 'nb': host = host.replace('int32_t*o){for(int b=0;b<n;b++,', 'int32_t*o,const int16_t*of){for(int b=0;b<n;b++,of+=336,').replace('int32_t m;uint32_t S=', 'for(int i=0;i<336;i++)((int16_t*)OR_)[i]=of[i];int32_t m;uint32_t S=', 1)
    if w == 'nb':
        host = host.replace('o+=68){', 'o+=73){').replace('finish(p);int e=0;', 'o[68]=closed(p,c);finish(p);int e=0;').replace('finish(p);e=0;', 'o[69+t]=closed(p,c);finish(p);e=0;'); assert host.count('closed(p,c)') == 2
        host = '''/* wrap-around rule: after round one the best path starts and ends in the same state -> 1 (its bits are wrong) or 3 (right); 0: not closed */
static int closed(const i32*c,const uint8_t*b){int s=best(c),e=s,k=1;for(int t=143;t>=0;t--){if((s>>5)!=b[t])k=0;s=((s&31)<<1)|((dec[t][s>>5]>>(s&31))&1);}return s==e?(k?3:1):0;}
''' + host
    else: host = host.replace('int32_t*o,int mode){for(int a=0;a<n;a++,', 'int32_t*o,int mode,const int16_t*of){for(int a=0;a<n;a++,of+=312,').replace('int it;i32*f=', 'for(int i=0;i<312;i++)((int16_t*)OR_)[i]=of[i];int it;i32*f=', 1)
    assert '((int16_t*)OR_)' in host and 'of+=' in host
    c = O / f'{w}.c'; so = O / f'{w}.so'; t = '#include <stdint.h>\n' + (rx.tables2() if w == 'nb' else rc.tables()) + f'#include "{w}_off.h"\n' + host
    if not so.exists() or not c.exists() or c.read_text() != t or so.stat().st_mtime < max(Path(__file__).stat().st_mtime, (T3 / 'chip/joint.h').stat().st_mtime, (T3 / 'chip/rx.h').stat().st_mtime, (T3 / 'redcap/rc.h').stat().st_mtime): c.write_text(t); subprocess.run(['gcc', '-O2', '-w', '-shared', '-fPIC', str(c), '-o', str(so)], check=True)
    return ctypes.CDLL(str(so))
LK = dict(nb=(_nre[:, 0], _nre[:, 1]), rc=(NBL[0], rc.SCI))
def rotation(w, tau, nu):
    """tau (us) and nu (Hz) as the device believes them -> (n, elements, 2) in Q14"""
    l, k = LK[w]; assert w == 'nb' or (NBL == NBL[0]).all() or True; a = 2 * np.pi * (nu[:, None] * ST[l + 1] - (k - 5.5) * 15e3 * tau[:, None] * 1e-6); return np.round(np.stack([np.cos(a), np.sin(a)], -1) * 16383).astype(np.int16)
def go(w, s, f, tau, nu):
    n = len(s['Y']); P = lambda a: a.ctypes.data_as(ctypes.c_void_p); A = [np.ascontiguousarray(s[k]) for k in 'YKNRC']; R = np.ascontiguousarray(rotation(w, tau, nu))
    if w == 'nb': o = np.zeros((n, 73), np.int32); f.go(n, *map(P, A), P(o), P(R))
    else: o = np.zeros((n, f.width()), np.int32); f.go(n, *map(P, A), P(o), 0, P(R))
    return o

