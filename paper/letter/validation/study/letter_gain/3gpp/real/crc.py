"""The receivers of recv.py with the real checksum: CRC-24A over the 144 bits of an NB-IoT block, CRC-16 over the 544 bits of a RedCap packet (TS 36.212, TS 38.212). Before, the comparison with the sent bits stood for it.
Every decoding now gives two results: the checksum passes (this is all the receiver sees) and the bits are right (only for the count). A wrong packet that passes is lost, and nobody notices."""
import recv; from recv import *
CRCS = '''
static int crc_pass(const uint8_t*b,int n,int w,uint32_t g){uint32_t r=0,top=1u<<(w-1),m=w==32?0xFFFFFFFFu:(1u<<w)-1;for(int i=0;i<n;i++){uint32_t f=((r&top)!=0)^b[i];r=(r<<1)&m;if(f)r^=g;}return r==0;}   /* over data and checksum: remainder 0 */
'''
def lib(w):
    """compiled as recv.lib, after text replacement; every replacement must match"""
    recv.lib(w); O = HM / 'build'; c = (O / f'{w}.c').read_text()
    def sub(a, b, k=1):
        nonlocal c; assert c.count(a) == k, (c.count(a), a); c = c.replace(a, b)
    if w == 'nb':
        sub('static int closed(', CRCS + 'static int closed('); sub('int s=best(c),e=s,k=1;', 'uint8_t u[144];int s=best(c),e=s,k=1;'); sub("if((s>>5)!=b[t])k=0;", "u[t]=s>>5;if((s>>5)!=b[t])k=0;")
        sub('return s==e?(k?3:1):0;', 'return s==e?(k?3:1)|(crc_pass(u,144,24,0x864CFB)?4:0):0;'); sub('o[13]=!e;', 'o[13]=(!e)|(crc_pass(bits,144,24,0x864CFB)?2:0);'); sub('q[11]=!e;', 'q[11]=(!e)|(crc_pass(bits,144,24,0x864CFB)?2:0);')
    else:
        h = (O / 'rc_off.h').read_text(); a = 'ok=1;for(int j=0;j<FI0;j++)if((post[j]<0)!=c[j]){ok=0;break;}'; assert h.count(a) == 1; h = h.replace(a, 'uint8_t u[FI0];ok=1;for(int j=0;j<FI0;j++){u[j]=post[j]<0;if(u[j]!=c[j])ok=0;}ok|=crc_pass(u,FI0,16,0x1021)?2:0;').replace('/* up to IT iterations', CRCS + '/* up to IT iterations'); (O / 'rc_crc.h').write_text(h); sub('#include "rc_off.h"', '#include "rc_crc.h"')
    f, so = O / f'{w}_crc.c', O / f'{w}_crc.so'
    if not so.exists() or not f.exists() or f.read_text() != c: f.write_text(c); t = O / f'{w}_crc_{__import__("os").getpid()}.so'; subprocess.run(['gcc', '-O2', '-w', '-shared', '-fPIC', str(f), '-o', str(t)], check=True); t.replace(so)
    return ctypes.CDLL(str(so))
def views(w, o):
    """-> outcomes as the receiver sees them, outcomes with the right bits, both in the old format; passes: (packets, decodings) checksum passes although the bits are wrong"""
    a, b = o.copy(), o.copy(); I = [13, 25, 37, 49, 61] if w == 'nb' else [0, 23]
    if w == 'nb':
        import rx; I = [13] + [14 + 12 * t + 11 for t in range(4)]; q = o[:, 68:73]; a[:, 68:73] = np.where(q > 0, np.where(q & 4, 3, 1), 0); b[:, 68:73] = q & 3
    a[:, I] = (o[:, I] >> 1) & 1; b[:, I] = o[:, I] & 1; x = (a[:, I] == 1) & (b[:, I] == 0)
    if w == 'nb': cl = o[:, 68:73]; x = np.where(cl > 0, (cl & 4 > 0) & (cl & 3 == 1), x)
    return a, b, x

