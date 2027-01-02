from decide import *
import crc,torch,os,time,multiprocessing as mp
torch.set_num_threads(1)
def inputs_split(w,split,channels):
    return np.concatenate([np.load(f'data/{w}_{split}_{ch}.npz')['o'] for ch in channels])
def fit(job):
    w,seed=job
    path=f'out/{w}_{seed}.npz'
    if Path(path).exists():return (path,'cached')
    s=time.time();a,b,false=crc.views(w,inputs_split(w,'fit',TRAIN[w]))
    d=data(w,b)
    model=train_nb(d,16,seed) if w=='nb' else rc_sel.train(d,16,seed)
    assert all(v.shape[0]==NQ[w] for k,v in model.items() if k!='H')
    np.savez(path,**model)
    return (w,seed,len(b),int(false.sum()),round(time.time()-s,1))
if __name__=='__main__':
    with mp.get_context('fork').Pool(int(os.getenv('JOBS',3))) as pool:
        for q in pool.imap_unordered(fit,[(w,i) for i in range(3) for w in ['nb','rc']]): print(q,flush=True)

