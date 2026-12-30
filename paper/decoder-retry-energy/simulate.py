"""Build disjoint evaluation packets. Model selection does not read these files."""
from generate import batch,ProcessPoolExecutor,Path,pd,os
if __name__=='__main__':
    Path('packets').mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.getenv('JOBS','6'))) as p:
        for case in ('mixed','noise','interference','persistent','reliable'):
            for k in ('nb','rc'):
                q=pd.concat(p.map(batch,[(k,case,i,500,11000000) for i in range(40)]),ignore_index=True)
                assert len(q)==20000
                q.to_csv(f'packets/test_{k}_{case}.csv.gz',index=False,float_format='%.7g',compression={'method':'gzip','compresslevel':2,'mtime':0})
                print(k,case,len(q),flush=True)
