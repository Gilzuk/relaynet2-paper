from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#122e47','axes.labelcolor':'#122e47','xtick.color':'#38536a','ytick.color':'#38536a','pdf.fonttype':42})
a=pd.concat([pd.read_csv('out/summary_'+s+'.csv') for s in ['test','sync']])
c=['#007775','#a94412']
fig,axes=plt.subplots(1,2,figsize=(11,5.75))
fig.subplots_adjust(left=.085,right=.97,bottom=.245,top=.685,wspace=.25)
fig.text(.035,.925,'When should the receiver test whether to stop?',size=19,weight='bold')
fig.text(.035,.858,'Above zero, testing inside the decoder saves cycles. Below zero, testing before decoding wins.',size=11.4)
for ax,(w,name) in zip(axes,[('rc','RedCap'),('nb','NB-IoT')]):
    ax.set_title(name,loc='left',size=14,weight='bold',pad=8)
    ax.axhline(0,color='#30455c',lw=1.3); ax.set_xscale('log')
    ax.axvline(1,lw=.85,color='#abb8c5',linestyle='--')
    for i,(sp,label) in enumerate([('test','Modeled offset errors'),('sync','Offsets estimated from simulated signals')]):
        q=a[(a.receiver==w)&(a.split==sp)].sort_values('x')
        assert len(q)==7
        x=q.x.values*(1.04 if i else 1/1.04)
        ax.errorbar(x,q.saving,yerr=[q.saving-q.lo,q.hi-q.saving],fmt=['o-','s--'][i],linewidth=2,elinewidth=1.25,markersize=5,capsize=3,color=c[i],label=label)
    ax.grid(axis='y',color='#d9e3ea',lw=.8);ax.set_axisbelow(True)
    for k in ax.spines:ax.spines[k].set_visible(False)
    ax.set_xticks([.1,.25,.5,1,2,5,10],['0.1','0.25','0.5','1','2','5','10'])
    ax.minorticks_off();ax.tick_params(length=0,pad=6)
    ax.set_xlabel('Decoder cycle multiplier',labelpad=8)
    ax.set_xlim(.08,12.5)
axes[0].set_ylabel('Cycles saved by testing inside (%)',labelpad=6)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.828),ncol=2,frameon=False,fontsize=10.4)
fig.text(.035,.078,'Points average four channels at matched delivery. Bars show paired 95% bootstrap intervals. Both policies test before joint detection.',size=9.6)
fig.text(.035,.036,'1× uses the reference decoder cycle model. The two series are offset slightly for visibility.',size=9.6)
fig.savefig('Crossover.png',dpi=180)
fig.savefig('Crossover.pdf')

