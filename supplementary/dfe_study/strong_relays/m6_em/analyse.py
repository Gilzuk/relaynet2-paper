"""python analyse.py -> results/summary.csv, contrasts.csv, verdicts.txt; paper/ieee/figures/em_values.tex, em_snr.tex, em_channels.tex"""
import sys; sys.argv=['x']; from run import *; import csv
OUT=R6.parents[3]/'paper'/'ieee'/'figures'; NB,BITS,B=200,19790,10000; g=np.random.default_rng(76006); rb=g.multinomial(NB,np.full(NB,1/NB),B)/NB; rr=g.multinomial(FITS,np.full(FITS,1/FITS),B)/FITS; A={}
for s,c in COND+[(10,'two')]:
    q=np.load(R6/'counts'/f'test_{c}_{s}.npz'); e=q['errors']/BITS; assert list(q['receivers'])==(TWO if c=='two' else RX) and len(e)==NB; A[s,c]=e
ix=RX.index
def get(s,c,k,m): return A[s,c][:,TWO.index(k)] if c=='two' else A[s,c][:,ix(k),:,m]          # blocks x runs; m: 0 relay, 1 destination
def boot(s,c,k,m): return np.einsum('bi,ij,bj->b',rb,get(s,c,k,m),rr,optimize=True)            # the same resamples for all receivers and conditions
def contrast(name,conds,a,r,m,level,status='secondary'):
    """geometric mean over the conditions of BER(a)/BER(r), minus one"""
    L=np.mean([np.log(boot(s,c,a,m)/boot(s,c,r,m)) for s,c in conds],0); v=np.mean([np.log(get(s,c,a,m).mean()/get(s,c,r,m).mean()) for s,c in conds]); q=(1-level)/2
    return dict(comparison=name,receiver=a,reference=r,errors='relay' if m==0 else 'destination',relative=np.exp(v)-1,lo=np.exp(np.quantile(L,q))-1,hi=np.exp(np.quantile(L,1-q))-1,level=level,status=status,blocks_better=int(sum((get(s,c,a,m).mean(1)<get(s,c,r,m).mean(1)).sum() for s,c in conds)),blocks=NB*len(conds))
NEW=[(10,c) for c in CASES[1:]]; R10=[(10,'reference')]; con=[]; add=lambda *a,**k:con.append(contrast(*a,**k)) or con[-1]
P=[add('reference 10 dB',R10,'em','learned',1,.9875,'primary 1'),add('nine changed channels',NEW,'em','learned',1,.9875,'primary 2'),add('reference 10 dB',R10,'em','nominal',1,.9875,'primary 3'),add('reference 10 dB, frames of 200',R10,'em_200','learned',1,.9875,'primary 4')]
for n,cs in [('reference 10 dB',R10),('nine changed channels',NEW)]+[(f'reference {s} dB',[(s,'reference')]) for s in (0,5,15)]+[(f'{c} 10 dB',[(10,c)]) for c in CASES[1:]]:
    for m in (0,1):
        for a,r in (('em','learned'),('em','linear'),('em','nominal'),('em','known'),('blind','learned'),('blind','em'),('em_hard','em'),('blind_hard','blind'),('em_200','em'),('em_20000','em'),('em_3steps','em'),('learned','learned_20'),('cma','cma_T'),('learned','cma')):
            if min(get(s,c,k,m).sum() for s,c in cs for k in (a,r))*BITS>=50*FITS: add(n,cs,a,r,m,.95)   # no ratio below 50 errors
for a,r in (('em','learned'),('em','nominal'),('em','known')): add('two saturated hops 10 dB',[(10,'two')],a,r,1,.95)
add('changed channels without the reversed echo (not in the protocol)',[q for q in NEW if q[1]!='signed'],'em','learned',1,.95)
bound=(-.1,-.1,0,0); V=[('HOLDS' if p['hi']<b else 'FAILS') for p,b in zip(P,bound)]
txt='\n'.join(f"{p['status']}: {p['comparison']}, {p['receiver']} against {p['reference']}: {100*p['relative']:.1f}% [{100*p['lo']:.1f}, {100*p['hi']:.1f}] -> {v}" for p,v in zip(P,V)); (R6/'results'/'verdicts.txt').write_text(txt+'\n'); print(txt)
rows=[dict(snr=s,channel=c,receiver=k,relay_ber='' if c=='two' else get(s,c,k,0).mean(),destination_ber=get(s,c,k,1).mean(),worst_block_relay='' if c=='two' else get(s,c,k,0).mean(1).max(),wrong_blocks='' if c=='two' else int((get(s,c,k,0).mean(1)>get(s,c,'known',0).mean(1)+.05).sum())) for s,c in COND+[(10,'two')] for k in (TWO if c=='two' else RX)]
for fn,t in (('summary',rows),('contrasts',con)):
    with open(R6/'results'/f'{fn}.csv','w',newline='') as h: w=csv.DictWriter(h,t[0]); w.writeheader(); w.writerows([{k:(f'{v:.6g}' if isinstance(v,float) else v) for k,v in r.items()} for r in t])
if __name__=='__main__':
    M=lambda s,c,k,m:100*get(s,c,k,m).mean(); C=lambda n,a,r,m=1:next(q for q in con if (q['comparison'],q['receiver'],q['reference'],q['errors'])==(n,a,r,('relay','destination')[m])); X={}
    def put(k,c,s=-1): X[k]=f"{100*s*c['relative']:.1f}"; X[k+'CI']='['+', '.join(f'{x:.1f}' for x in sorted((100*s*c['lo'],100*s*c['hi'])))+']'
    for k,p in zip(('Ref','New','Nom','Short'),P): put(k,p)
    put('RefR',C('reference 10 dB','em','learned',0)); put('NewR',C('nine changed channels','em','learned',0)); put('Kn',C('reference 10 dB','em','known',0),1); put('KnNew',C('nine changed channels','em','known',0),1); put('Blind',C('reference 10 dB','blind','learned')); put('BlindNew',C('nine changed channels','blind','learned')); put('Hard',C('reference 10 dB','em_hard','em',0),1); put('HardFive',C('reference 5 dB','em_hard','em',0),1); put('HardNew',C('nine changed channels','em_hard','em',0),1); put('Two',C('two saturated hops 10 dB','em','learned')); put('TwoNom',C('two saturated hops 10 dB','em','nominal'))
    put('NewRest',C('changed channels without the reversed echo (not in the protocol)','em','learned')); z=[-100*C(f'{c} 10 dB','em','learned')['relative'] for c in CASES[1:]]; X['NewLo'],X['NewHi']=f'{min(z):.0f}',f'{max(z):.0f}'; X['RandWrong']=next(r['wrong_blocks'] for r in rows if (r['snr'],r['channel'],r['receiver'])==(10,'reference','one_random'))
    for k,c in (('Learned','learned'),('Nominal','nominal'),('Em','em'),('Known','known')): X['T'+k]=f"{get(10,'two',c,1).mean():.5f}"; X['R'+k]=f"{M(10,'reference',c,0):.2f}"; X['D'+k]=f"{M(10,'reference',c,1):.2f}"
    X['OneRand']=f"{M(10,'reference','one_random',0):.0f}"; X['Cma']=f"{M(10,'reference','cma',0):.2f}"; X['CmaT']=f"{M(10,'reference','cma_T',0):.2f}"; X['Dd']=f"{M(10,'reference','dd',0):.2f}"; X['WinRef']=P[0]['blocks_better']; X['WinNew']=P[1]['blocks_better']
    for k,(s,c) in dict(Zero=(0,'reference'),Five=(5,'reference'),Ten=(10,'reference'),Sat=(10,'A045')).items(): X['Wrong'+k]=next(r['wrong_blocks'] for r in rows if (r['snr'],r['channel'],r['receiver'])==(s,c,'blind')); X['WrongEm'+k]=next(r['wrong_blocks'] for r in rows if (r['snr'],r['channel'],r['receiver'])==(s,c,'em'))
    (OUT/'em_values.tex').write_text('% generated by m6_em/analyse.py\n'+''.join(f'\\newcommand{{\\em{k}}}{{{v}}}\n' for k,v in X.items()))
    lab=dict(linear='Linear DFE',learned='Learned DFE',nominal='Nominal trellis',em='EM, from the family',em_200='\\quad frames of 200',em_20000='\\quad frames of 20{,}000',em_3steps='\\quad three steps',em_hard='\\quad hard decisions',blind='EM, no prior knowledge',blind_hard='\\quad hard decisions',one_random='\\quad one random start',cma='CMA, corrected',dd='Decision-directed trellis',known='Known channel')
    def line(k,cols):
        t=[]
        for s,c,u,d in cols: v=[u*get(s,c,j,0).mean() for j in lab if j!='known']; x=u*get(s,c,k,0).mean(); f=f'{x:.{d}f}'; t.append(f'\\textbf{{{f}}}' if k!='known' and f==f'{min(v):.{d}f}' else f)
        return lab[k]+' & '+' & '.join(t)+'\\\\\n'
    for fn,cols in (('em_snr',[(s,'reference',100,2 if s in(5,10) else 1) for s in (0,5,10)]+[(15,'reference',1e3,2)]),('em_channels',[(10,c,100,2) for c in CASES[1:]])): (OUT/f'{fn}.tex').write_text('% generated by m6_em/analyse.py\n'+''.join(line(k,cols) for k in lab)); print((OUT/f'{fn}.tex').read_text())
    print(X)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':8,'font.family':'serif','mathtext.fontset':'cm','pdf.fonttype':42}); fg,ax=plt.subplots(figsize=(3.45,2.75)); names=dict(reference='As trained',slow='Echoes move slowly',fast='Echoes move fast',clip='Hard clipping',complex='Complex echoes',drift='Phase drift',fourth='One more echo',A07='Saturation $A=0.7$',A045='Saturation $A=0.45$',signed='Echo with reversed sign')
    for k,c,m,l,z,dy in (('learned','#eb6834','o','Learned DFE',3,-.2),('nominal','#7fb0ea','D','Nominal trellis',3,.2),('em','#2a78d6','s','EM, no known symbols',4,0),('known','#222222','|','Known channel',5,0)):
        ax.plot([M(10,q,k,0) for q in names],np.arange(len(names))+dy,ls='',marker=m,color=c,ms=9 if m=='|' else 4.6,mew=1.4 if m=='|' else .5,mec=c if m=='|' else 'white',label=l,zorder=z)
    ax.set_xscale('log'); ax.set_yticks(range(len(names)),names.values()); ax.invert_yaxis(); ax.set_xlim(.04,70); ax.set_xticks((.1,1,10,50),('0.1','1','10','50')); ax.minorticks_off(); ax.set_xlabel('Relay BER at 10 dB (%)'); ax.grid(color='#e7e7e7',lw=.5); ax.set_axisbelow(True); [ax.spines[q].set_visible(False) for q in ('top','right','left')]; ax.tick_params(axis='y',length=0)
    fg.tight_layout(pad=.3,rect=(0,0,1,.89)); fg.legend(*ax.get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,fontsize=7,columnspacing=1.4,labelspacing=.25,handletextpad=.3); fg.savefig(OUT/'em.pdf',metadata={'CreationDate':None}); fg.savefig(R6/'results'/'em.png',dpi=200)
