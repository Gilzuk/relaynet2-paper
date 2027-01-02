from score import *
for w in ('rc','nb'):
 o=inputs_split(w,'cal',TRAIN[w]);a,_,f=crc.views(w,o);d=data(w,a)
 scores=[np.random.default_rng(k).integers(-10000,10000,v.shape[:-1]) for k,v in enumerate(inputs(w,d))]
 b=d,scores,f.any(1)
 for m in [0,1]:
    grid=np.stack([np.quantile(v,Q).astype('i8') for v in scores])
    check(w,b,m,matrix(w,b,m,grid),grid)
    print(w,m,'verified')
