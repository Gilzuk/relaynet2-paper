from functools import lru_cache
import ctypes as ct, numpy as np, subprocess,tempfile
@lru_cache(None)
def kernel():
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['gcc','-std=c11','-O3','-fPIC','-shared','joint.c','-lm','-o',tmp+'/joint.so'],check=True)
        f=ct.CDLL(tmp+'/joint.so').refine
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
    f.restype=None
    return f

def joint(p,y,n):
    assert p.shape[:2]==y.shape[:2]==n.shape
    p,y,n=[np.ascontiguousarray(v,dtype=t) for v,t in [(p,complex),(y,complex),(n,float)]]
    out=np.empty_like(y)
    if len(y):kernel()(n.size,p.shape[-1],y.shape[-1],*[v.ctypes.data for v in (p,y,n,out)])
    assert np.isfinite(out).all()
    return out
