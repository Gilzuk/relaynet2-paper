"""The integer receivers of the letter on a GPU. No second implementation: joint.h, rx.h and rc.h are turned into CUDA by text replacement (state into a struct, one per thread; tables into constant memory) and give the same integers as on the CPU, which every run checks first.
nb(signals) and rc_(packets) return the arrays of go() in ../chip/rx.py and ../redcap/rc.py. Without nvcc the converted code is compiled with g++ for a test on this computer. python gpu.py: check and speed"""
import sys, re, ctypes, subprocess, shutil, time, os; from pathlib import Path; HG = Path(__file__).resolve().parent; T3 = HG.parent; _v = sys.argv; sys.argv = ['x']; sys.path[:0] = [str(T3 / 'redcap'), str(T3 / 'chip'), str(T3)]
import numpy as np, rx, rc; sys.argv = _v
NVCC = shutil.which('nvcc') or ('/usr/local/cuda/bin/nvcc' if os.path.exists('/usr/local/cuda/bin/nvcc') else None)
PRE = '''#include <stdint.h>
#include <stdlib.h>
#ifdef __CUDACC__
#define DEV __device__
#define TAB_ __constant__ const
#define __builtin_clz __clz
#else
#define DEV
#define TAB_ static const
#endif
'''
RUN = '''
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <stdio.h>
#define OK_(x) {cudaError_t e=x;if(e){fprintf(stderr,"cuda: %s\\n",cudaGetErrorString(e));exit(1);}}
__global__ void kern(int n,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o){int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=n)return;S_ s;s.one(y+(size_t)b*YN,k+(size_t)b*KN,n0+(size_t)b*NN,rn+(size_t)b*RN,c+(size_t)b*CN,o+(size_t)b*W_);}
template<class T>static T*up(const T*p,size_t n){T*d;OK_(cudaMalloc(&d,n*sizeof(T)));OK_(cudaMemcpy(d,p,n*sizeof(T),cudaMemcpyHostToDevice));return d;}
extern "C" void go(int n,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o){static int set=0;if(!set){OK_(cudaDeviceSetLimit(cudaLimitStackSize,sizeof(S_)+8192));set=1;}
 size_t N=n;int16_t*a=up(y,N*YN),*r=up(rn,N*RN);uint8_t*b=up(k,N*KN),*d=up(c,N*CN);int32_t*e=up(n0,N*NN),*f;OK_(cudaMalloc(&f,N*W_*4));kern<<<(n+63)/64,64>>>(n,a,b,e,r,d,f);OK_(cudaGetLastError());OK_(cudaDeviceSynchronize());OK_(cudaMemcpy(o,f,N*W_*4,cudaMemcpyDeviceToHost));cudaFree(a);cudaFree(r);cudaFree(b);cudaFree(d);cudaFree(e);cudaFree(f);}
#else
extern "C" void go(int n,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o){for(size_t b=0;b<n;b++){S_*s=(S_*)malloc(sizeof(S_));s->one(y+b*YN,k+b*KN,n0+b*NN,rn+b*RN,c+b*CN,o+b*W_);free(s);}}
#endif
'''
NBONE = '''DEV void one(const int16_t*y_,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o){const int16_t(*y)[2]=(const int16_t(*)[2])y_;for(int i=0;i<432;i++)((int8_t*)xs)[i]=0;    /* bits that are not sent */
 int32_t m;uint32_t S=simple(y,k,&m);feat1(y,S,m,n0[0],o);int32_t*p=first_round();peek(p,o+8);finish(p);int e=0;for(int i=0;i<144;i++)e+=bits[i]!=c[i];o[13]=!e;
 for(int t=0;t<4;t++){int32_t*q=o+14+12*t;joint_attempt(y,k,n0[0],(const int16_t(*)[2])(rn+8*t));load(LL,&m);feat2(m,q);p=first_round();peek(p,q+6);finish(p);e=0;for(int i=0;i<144;i++)e+=bits[i]!=c[i];q[11]=!e;}}
'''
def convert(h):
    """C header -> (file scope part, struct members)"""
    top, out = [], []
    for l in h.splitlines():
        if l.startswith('#include'): continue
        if l.startswith(('#', ' ', '/*', 'typedef')) or not l: (top if l.startswith(('#define NPI', '#define NEL', '#define E1', 'typedef')) else out).append(l); continue
        if l.startswith('static const int8_t SR'): top.append(l.replace('static const', 'TAB_')); continue
        f = re.match(r'(static )?(inline )?([\w]+ ?\*?)(\w+)\(', l)                                     # a function; everything else at the left margin is state
        if f and '=' not in l[:f.end()]: out.append('DEV ' + l[len(f.group(1) or '') + len(f.group(2) or ''):])
        else: out.append(l.replace('static ', '') if l.startswith('static') else l)
    return '\n'.join(top), '\n'.join(out)
def source(which):
    J, H = (T3 / 'chip/joint.h').read_text(), (T3 / ('chip/rx.h' if which == 'nb' else 'redcap/rc.h')).read_text(); (t1, b1), (t2, b2) = convert(J), convert(H); tab = (rx.tables2() if which == 'nb' else rc.tables()).replace('static const', 'TAB_')
    if which == 'nb': one = NBONE; dim = dict(YN=336, KN=8, NN=1, RN=32, CN=144, W_=68)
    else:
        g = rc.HOST; a, z = g.index('int it;i32*f'), g.rindex('}}'); one = 'DEV void one(const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o){const int mode=0;' + g[a:z].replace('(void*)', '(const int16_t(*)[2])') + '}\n'; NB, N, P = rc.NB_, rc.NEL, rc.NPI; dim = dict(YN=NB * N * 2, KN=NB * P, NN=NB, RN=rc.TRY * NB * 8, CN=rc.FI0, W_=(1 + rc.TRY) * (3 + rc.IT) + NB * (3 + 4 * rc.TRY))
    t2 = t2 if which == 'nb' else t2 + '\n#define W W_'; d1 = '#define NPI 8\n#define NEL 168\n#define E1 32\n' if which == 'nb' else ''; t1 = '\n'.join(l for l in t1.splitlines() if not l.startswith('#define')); b1 = re.sub(r'#ifndef NPI.*?#endif\n', '', b1, flags=re.S)
    return PRE + ''.join(f'#define {k} {v}\n' for k, v in dim.items()) + d1 + t2.replace('#define W W_', '') + '\n' + t1 + '\n' + tab + 'struct S_{\n' + b1 + '\n' + b2 + '\n' + one + '};\n' + RUN, dim
_L = {}
def lib(which):
    if which not in _L:
        O = HG / 'build'; O.mkdir(exist_ok=True); s, dim = source(which); f = O / f'{which}.{"cu" if NVCC else "cpp"}'; so = O / f'{which}.so'
        if not so.exists() or not f.exists() or f.read_text() != s: f.write_text(s); subprocess.run([NVCC, '-O3', '-w', '-shared', '-Xcompiler', '-fPIC', str(f), '-o', str(so)] if NVCC else ['g++', '-O2', '-w', '-fpermissive', '-shared', '-fPIC', str(f), '-o', str(so)], check=True)
        _L[which] = (ctypes.CDLL(str(so)).go, dim['W_'])
    return _L[which]
def go(which, s):
    f, w = lib(which); n = len(s['Y']); o = np.zeros((n, w), np.int32); f(n, *((lambda a: a.ctypes.data_as(ctypes.c_void_p))(np.ascontiguousarray(s[k])) for k in 'YKNRC'), o.ctypes.data_as(ctypes.c_void_p)); return o
def check(which, n=400):
    """same integers as the CPU code of the letter, on every channel"""
    for i, c in enumerate(('EPA', 'ETU', 'robot1') if which == 'nb' else ('TDL-A30', 'TDL-B100', 'robot1')):
        if which == 'nb': s = rx.signals(c, n, 777000 + i); a = rx.go(s, rx.lib())
        else: s = rc.packets(c, n, 777000 + i)[0]; a = rc.go(s, rc.lib())
        b = go(which, s); assert np.array_equal(a, b), (which, c, 'differs in', int((a != b).any(1).sum()), 'of', n, 'columns', np.flatnonzero((a != b).any(0))[:20])
    print(which, 'GPU' if NVCC else 'converted code on the CPU', 'gives the same integers as the CPU code on', 3 * n, 'blocks', flush=True)
if __name__ == '__main__':
    for w, n in (('nb', 40000), ('rc', 20000)):
        check(w)
        if NVCC: s = rx.signals('EPA', n, 5) if w == 'nb' else rc.packets('TDL-A30', n, 5)[0]; t = time.time(); go(w, s); print(w, 'GPU', round((time.time() - t) / n * 1e6, 2), 'us per block', flush=True)
