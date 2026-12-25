"""The original kernel against the streaming archive (NN2, 46 inputs). Usage: python archived_kernel_check.py WORKDIR"""
from common import *
import service as sv
src=Path('implementation.cpp').read_text()
fr=np.load(HERE.parent/'streaming/tuned_steps_frames.npz');nm=list(fr['variants'])
def f(job):
    b,h,hz,mu=job;info,p,y=hall(b,120,60,hz);sv.run=G[mu];return (sv.rx(y,p,1,None,P,F)!=info).sum(1)
G={}
for mu in(.025,.05,.2):
    s=src
    for a,o in[("D=358","D=46"),("i<129","i<17"),("t+i-16","t+i-4"),("i<100","i<12"),("x[258+i]","x[34+i]"),("step=.05;",f"step={mu};")]:s=s.replace(a,o)
    Path(f'fp{mu}.cpp').write_text(s);subprocess.run(f'g++ -O3 -std=c++17 -march=native -ffast-math -shared -fPIC fp{mu}.cpp -o fp{mu}.so'.split(),check=True)
    G[mu]=c.ct.CDLL(f'./fp{mu}.so').run;G[mu].argtypes=sv.run.argtypes;G[mu].restype=None
for h,(hz,mu) in enumerate(((5,.025),(20,.05),(70,.2))):
    z=run(f,[(b,h,hz,mu) for b in range(4600,6600)]);print(hz,'committed kernel here vs archive:',(z==fr['test'][:,h,nm.index(f'NN94_mu{mu:g}')]).all(1).sum(),'of 2000')
