"""Second look on unfamiliar channels: detect the frame, re-estimate the branch table from all its decisions, detect again.  Rules: ../SECOND_LOOK.md
python second_look.py prior SNR | tune SNR | dev|test SNR [BLOCKS] | analyse"""
from prepare import *
import pickle,csv
FEW=[10,25]; START=('lmmse','rapp','neural'); PASS=(0,1,3); RX=[f'{k}_{p}' for k in START for p in PASS]+['genie']; FA=C3['kalman_grid']['noise_factor']
ck=lambda snr:ROOT3/'checkpoints'/f'second_{snr}.pkl'
def restimate(z,d,pr,fv):
    """posterior mean of the table given the decisions of the whole frame; the prior is the second-order statistics of the broad set"""
    n_=len(z); j=B2.states(d[None],L)[0,L-1:]; h=np.where(j&S,j&(S-1),(J-1-j)&(S-1)); sg=np.where(j&S,1.,-1.); c=np.bincount(h,minlength=S); a=np.bincount(h,z[L-1:]*sg,S)/np.maximum(c,1)
    i=np.flatnonzero(c); C=pr['C']; return pr['m']+C[:,i]@np.linalg.solve(C[np.ix_(i,i)]+np.diag(fv/c[i]),a[i]-pr['m'][i])
def passes(kind,Z,P,snr,K,fa2=None,upto=3):
    """decisions after 0, 1, ... repeated passes"""
    pr=K['pr'][P]; v=var(snr); fa,q=K['set'][P][kind]; m,C=start(kind,Z,P,pr,v); D=[np.array([kalman(z,P,m[i],C[i],fa*v,q,P)[0] for i,z in enumerate(Z)])]; fa2=fa2 or K['fa2'][P][kind]
    for _ in range(upto): D.append(np.array([kalman(z,P,restimate(z,d,pr,fa2*v),np.eye(S),v,0.,P,1)[0] for z,d in zip(Z,D[-1])]))
    return D
def make_prior(snr):
    s=json.loads((ROOT3/'results'/f'preparation_snr{snr}.json').read_text())
    with Pool(2) as p: pr=dict(zip(FEW,p.map(prior,[(P,snr) for P in FEW])))
    pickle.dump(dict(pr=pr,set={P:{k:tuple(s[str(P)]['settings'][k]['setting']) for k in START} for P in FEW}),open(ck(snr),'wb')); print({P:(pr[P]['mse'],s[str(P)]['mse']) for P in FEW})
def tune2(snr):
    K=pickle.load(open(ck(snr),'rb')); K['fa2']={}; o={}
    for P in FEW:
        set_pilot(P); Z,X,_=frames(TAG3['val'],'covered',P,snr,C3['validation_frames']); K['fa2'][P]={}
        for k in START: e=[errors(passes(k,Z,P,snr,K,fa,1)[1],X,P)[:,0].sum()/(N*len(Z)) for fa in FA]; K['fa2'][P][k]=FA[int(np.argmin(e))]; o[f'{P}_{k}']=dict(noise_factor=K['fa2'][P][k],validation_ber=e)
    pickle.dump(K,open(ck(snr),'wb')); json.dump(o,open(ROOT3/'results'/f'second_tuning_snr{snr}.json','w'),indent=1,default=float); print({k:v['noise_factor'] for k,v in o.items()})
_K={}
def job2(a):
    tag,cell,P,snr,b=a
    if snr not in _K: _K[snr]=pickle.load(open(ck(snr),'rb'))
    set_pilot(P); K=_K[snr]; k=50; g=np.random.default_rng([tag,CELLS.index(cell),P,snr,b]); x,s=symbols(g,k,P); H=[(*draw(g,cell,k),g.uniform(0,2*np.pi,k),noise(g,k,s.shape[1],snr)) for _ in range(2)]
    def hop(s,q): h,f,ph,w=q; Z,r=align(send(s,h,f,ph,w),P); return Z,table(h,f,ph,r)
    Z,t=hop(s,H[0]); o=np.zeros((k,2,len(RX)),int); gen=lambda Z,t:np.array([kalman(z,P,m,np.eye(S),var(snr),0.,P,1)[0] for z,m in zip(Z,t)])
    for i,kd in enumerate(START):
        R1=passes(kd,Z,P,snr,K)
        for j,p in enumerate(PASS): r=3*i+j; o[:,0,r]=errors(R1[p],x,P)[:,0]; o[:,1,r]=errors(passes(kd,hop(R1[p],H[1])[0],P,snr,K,upto=p)[p],x,P)[:,0]
    D=gen(Z,t); o[:,0,-1]=errors(D,x,P)[:,0]; o[:,1,-1]=errors(gen(*hop(D,H[1])),x,P)[:,0]; return o
def score(name,snr,B):
    """test: new blocks 1000, 1001, ... (groups of 50); old: the first blocks of the published test, to check that they are reproduced"""
    off=1000 if name=='test' else 0; tag=TAG3['dev'] if name=='dev' else TAG3['test']; J_=[(tag,c,P,snr,b+off) for b in range(B//50) for c in CELLS for P in FEW]
    with Pool(4) as p: o=p.map(job2,J_,chunksize=1)
    c=np.array([[np.concatenate([v for a,v in zip(J_,o) if a[1]==cell and a[2]==P]) for P in FEW] for cell in CELLS]); print(name,snr)
    for i,cell in enumerate(CELLS):
        for j,P in enumerate(FEW): print(cell.ljust(9),P,' '.join(f'{r} {x:.4f}' for r,x in zip(RX,c[i,j,:,1].mean(0)/N)))
    if name=='old':
        z=np.load(ROOT3/'counts'/f'test_snr{snr}.npz'); R=list(z['receivers'])
        for k in ('lmmse','rapp','neural','genie'): print(k,'blocks that differ from the published run:',int((z['errors'][:,:2,:B,:,R.index(k),0]!=c[...,RX.index(k if k=='genie' else k+'_0')]).any(-1).sum()),'of',c[...,0,0].size)
    else: np.savez_compressed(ROOT3/'counts'/f'second_{name}_snr{snr}.npz',errors=c.astype('u2'),cells=CELLS,pilots=FEW,receivers=RX)
if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='prior': build(); make_prior(int(a[1]))
    elif a[0]=='tune': tune2(int(a[1]))
    elif a[0]!='analyse': score(a[0],int(a[1]),int(a[2]) if len(a)>2 else 2000)
    else:
        from analyse_second import main; main()
