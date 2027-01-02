from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,NullLocator
d=Path(__file__).resolve().parent
a=pd.read_csv(d/'results/sweep.csv')
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6})
fig,ax=plt.subplots(figsize=(3.47,1.94))
fig.subplots_adjust(left=.147,bottom=.228,top=.859,right=.97)
ax.set_xscale('log')
ax.set_xlim(.066,8.5);ax.set_ylim(-15,16)
ax.set_xticks([.075,.2,.5,1,3,7.5],['0.075','0.2','0.5','1','3','7.5'])
ax.xaxis.set_minor_locator(NullLocator())
ax.set_yticks([-10,-5,0,5,10,15])
ax.grid(axis='y',color='#d6dbe0',linewidth=.45)
ax.axhline(0,color='#334455',lw=.8)
ax.axvline(1,color='#8b9196',lw=.7,ls=':')
for w,c,m,n in [('rc','#BC451D','o','RedCap'),('nb','#005E8F','s','NB-IoT')]:
    for group,ls in [('original','-'),('stress','--')]:
        u=a[(a.receiver==w)&(a.group==group)].groupby('x').net_benefit.mean()
        ax.plot(u.index,u.values,ls=ls,color=c,lw=1.15,marker=m,ms=3,mec=c,mew=.7,mfc=c if ls=='-' else 'white',label=n if ls=='-' else None)
ax.spines[['right','top']].set_visible(False)
ax.tick_params(pad=1.5,length=2,labelsize=7.5)
ax.set_ylabel('Net saving from waiting (%)',fontsize=7.8,labelpad=1.8)
ax.set_xlabel('Decoder cost multiplier, $x$',labelpad=.8)
h,l=ax.get_legend_handles_labels()
h.append(Line2D([],[],ls='--',color='0.25',lw=1,marker='o',ms=3,mfc='white',mew=.7))
ax.legend(h,l+['Doubled delays'],loc='upper center',bbox_to_anchor=(.46,1.253),fontsize=7.7,ncol=3,frameon=False,columnspacing=1.1,handletextpad=.45,handlelength=1.7)
fig.savefig(d/'fig_wait.pdf',metadata={'CreationDate':None})

