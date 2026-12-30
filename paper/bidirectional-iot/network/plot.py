"""Coordination effect with identical allocation weights."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
d=pd.read_csv('results/fresh_contrast.csv').query("metric=='delivery_pct' and comparison=='priceBlind'")
f,ax=plt.subplots(figsize=(3.5,2.05))
f.subplots_adjust(left=.295,right=.96,top=.97,bottom=.24)
for j,(k,l,col) in enumerate([('rc',1,'#065E59'),('rc',5,'#065E59'),('nb',1,'#234C89'),('nb',5,'#234C89')]):
    z=d[(d.code==k)&(d.lag==l)].sort_values('load')
    ax.errorbar(z.delta,np.arange(3)+(j-1.5)*.20,xerr=z.half12,fmt='o' if l==1 else 's',markersize=4,
                mfc=col if l==1 else 'white',color=col,capsize=1.6,lw=1)
ax.set(yticks=[0,1,2],yticklabels=['Light (0.45)','Busy (0.75)','Heavy (0.95)'],xticks=[0,1,2,3],xlim=(-.6,3.6),ylim=(2.49,-.49))
ax.set_xlabel('On-time delivery change (points)',labelpad=2)
ax.grid(axis='x',color='#D6DDE2',lw=.5);ax.axvline(0,color='#495C68',lw=.8)
for z in [.5,1.5]:ax.axhline(z,color='#CAD6DC',lw=.6)
ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=2)
f.savefig('coordination.pdf')
