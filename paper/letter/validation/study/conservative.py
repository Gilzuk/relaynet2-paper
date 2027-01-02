"""Additional sensitivity test motivated by old sync performance. Single threshold index, no mixing."""
from predict import *
from fresh import profiles
import sys
def set_indices():
    rows=[]
    for w in ['rc','nb']:
        u=np.stack([np.mean([bank(w,k,'sync',ch).mean(2) for k in range(3)],0) for ch in profiles[w][:4]])
        for i,name in enumerate(ARMS):
            a=u[:,i];gaps=a[:,-1:,0]-a[:,:,0]
            eligible=gaps.max(0)<=loss[w]+1.e-10
            costs=a[:,:,1:].sum(-1).mean(0)
            use=np.argmin(np.where(eligible,costs,np.inf))
            rows.append([w,name,use,100*gaps[:,use].max(),100*loss[w],costs[use]])
    df=pd.DataFrame(rows,columns='receiver arm index worst_old_pp budget_pp cycles'.split())
    print(df)
    df.to_csv('confirm/conservative_indices.csv',index=False)
def test_indices():
    a=pd.read_csv('confirm/conservative_indices.csv')
    rows=[]
    for w in ['rc','nb']:
        for j,ch in enumerate(profiles[w]):
            u=np.mean([bank(w,k,'fresh',ch).mean(2) for k in range(3)],0)
            for i,name in enumerate(ARMS):
                idx=int(a.query('receiver==@w and arm==@name')['index'].iloc[0])
                r=u[i,idx]
                full=u[0,-1];drop=full[0]-r[0]
                rows.append([w,ch,name,idx,full[0],r[0],100*drop,100*loss[w],drop<=loss[w]+1.e-10,r[1:].sum(),full[1:].sum()])
    df=pd.DataFrame(rows,columns='receiver channel arm index full delivery loss_pp budget_pp meets cycles full_cycles'.split())
    df.to_csv('confirm/conservative_audit.csv',index=False)
    print(df.groupby(['receiver','arm']).agg({'meets':'sum','loss_pp':'mean'}))
if __name__=='__main__':
    if '--test' in sys.argv:test_indices()
    else:set_indices()
