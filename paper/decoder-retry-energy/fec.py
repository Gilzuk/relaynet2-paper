"""Integer project decoder kernels and CRC checks for paired downlink copies."""
from codes import *
import ctypes as ct,subprocess,tempfile,pandas as pd
from concurrent.futures import ProcessPoolExecutor
def decoder(kind):
    def arr(name,v): return 'static const int '+name+'[]={'+','.join(map(str,v))+'};\n'
    source='#include <stdint.h>\n#include <string.h>\ntypedef int32_t i32;\n'
    if kind=='rc':
        h=Path('input/rc.h').read_text()
        source+=f'#define ZC {ZC}\n#define NROW {NROW}\n#define NCOL {NCOL}\n#define NEDGE {NEDGE}\n'
        source+=arr('RP_',np.r_[0,np.bincount(BG[:,0]).cumsum()]).replace('const int ','const int ')
        for k,v in [('EC',BG[:,1]),('ES',BG[:,2])]: source+=arr(k,v).replace('const int ','const uint8_t ')
        source+=arr('pos',SENT)
        source+=h[h.index('static int8_t in_'):h.index('static i32 lg(')]+h[h.index('static void start('):h.index('/* up to IT')]
        source+="""
void go(int n,const int8_t*x,uint8_t*y,int32_t*rounds){
 for(int k=0;k<n;k++){
  memset(in_,0,sizeof(in_)); for(int i=544;i<720;i++)in_[i]=63;
  for(int i=0;i<1728;i++)in_[pos[i]]=*x++;
  start(); int t=0; while(t<20){t++;if(!iterate()) break;} rounds[k]=t;
  for(int j=0;j<544;j++) *y++=post[j]<0;
 }}
"""
    else:
        h=Path('input/rx.h').read_text()
        source+=arr('CB',CB)+arr('RMI',RM)
        source+='static i32 Mx[2][64];static int8_t xs[3][144];static uint32_t dec[432][2];static uint8_t bits[144];\n'
        source+=h[h.index('static i32*round_'):h.index('static void peek')].replace('if(out&&t>=144&&t<288)','if(out==2)bits[t]=s>>5;else if(out&&t>=144&&t<288)')
        source+=h[h.index('static i32*first_round'):h.index('#ifdef SELECTOR')]
        source+="""
void go(int n,const int8_t*x,uint8_t*y,int32_t*rounds){
 for(int k=0;k<n;k++){
  memset(xs,0,sizeof(xs));for(int i=0;i<320;i++)((int8_t*)xs)[RMI[i]]=*x++;
  i32*m=first_round();int b=best(m);rounds[k]=1;
  if(trace(144,0,b,2)!=b){finish(m);rounds[k]=3;}
  memcpy(y,bits,144);y+=144;
 }}
"""
    with tempfile.TemporaryDirectory() as tmp:
        so=tmp+'/run.so'
        subprocess.run(['gcc','-O3','-fPIC','-shared','-xc','-','-o',so],input=source,text=True,check=True)
        f=ct.CDLL(so).go
    f.argtypes=[ct.c_int]+[ct.c_void_p]*3; f.restype=None
    def call(r,c):
        # Uniform quantization with mean magnitude scale 12 and saturation at 31.
        x=np.ascontiguousarray(np.clip(np.trunc(12*r/np.mean(abs(r),axis=1,keepdims=True)),-31,31),dtype='i1')
        y=np.empty(c.shape,dtype='u1'); t=np.empty(len(c),dtype='i4')
        f(len(c),x.ctypes.data,y.ctypes.data,t.ctypes.data)
        good=np.all(y==c,axis=1)
        crc=crc16(y[:,:528]) if kind=='rc' else y[:,:120]@CR%2
        accept=np.all(crc==y[:,-crc.shape[1]:],axis=1)
        assert np.all(accept[good])
        return good,accept,t
    return call
