"""Find every winning interval by intersecting all component lines."""
import pandas as pd,numpy as np,itertools
def lines(k):
    data=pd.read_csv('results/results.csv')
    d=data[(data.receiver==k)&(data.profile!='reliable')]
    rules={'immediate':np.array([[0.,0.]])}
    for name,q in d.groupby('policy'):
        if q.gross_upper_pct.max()<=.5 and q.extra_upper_pct.max()<=1:
            rules[name]=np.c_[q.B_lower_mJ,-q.extra_upper_pct/100]
    return rules
def value(r,x):
    return {j:(q[:,0]+q[:,1]*x).min() for j,q in r.items()}
def switches(k):
    r=lines(k)
    pts={0.}
    for (b,m),(a,p) in itertools.combinations(np.vstack(list(r.values())),2):
        if m!=p and (a-b)/(m-p)>0:pts.add((a-b)/(m-p))
    pts=sorted(pts);pts.append(pts[-1]+1)
    rows=[]
    for x,y in zip(pts,pts[1:]):
        d=value(r,(x+y)/2)
        name=max(d,key=d.get)
        if not rows or name!=rows[-1][2]:rows.append([k,x,name,1000*value(r,x)[name]])
    return rows
if __name__=='__main__':
    df=pd.DataFrame(switches('rc')+switches('nb'),columns=['receiver','from_mJ','winner','start_lower_uJ'])
    print(df.to_string(index=False))
    df.to_csv('results/envelope.csv',index=False,float_format='%.10g')
