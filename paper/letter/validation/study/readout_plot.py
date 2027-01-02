import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.lines import Line2D
a=pd.read_csv("control/summary.csv")
ink='#172F48'
plt.rcParams.update({'text.color':ink,'font.family':'DejaVu Sans','axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink,'font.size':11})
fig,(l,r)=plt.subplots(1,2,figsize=(11.2,5.25),gridspec_kw={'width_ratios':[1.4,1]})
fig.subplots_adjust(left=.20,right=.94,bottom=.235,top=.715,wspace=.24)
fig.text(.032,.917,'Do decoder readings save enough cycles to justify waiting?',size=18,weight='bold')
fig.text(.033,.853,'All values use the same baseline of 100 cycles for deciding before decoding, at matched delivery.',size=11.7)
names=['RedCap\nModeled errors','RedCap\nSimulated sync','NB-IoT\nModeled errors','NB-IoT\nSimulated sync']
for i,(w,sp) in enumerate([('rc','test'),('rc','sync'),('nb','test'),('nb','sync')]):
    b=a[(a.receiver==w)&(a.split==sp)].set_index('metric')
    y=3-i
    for j,(k,col) in enumerate([('delay_cost','#A44B13'),('readout_benefit','#007675')]):
        v=b.loc[k,'estimate']
        l.barh(y+.158*(1-2*j),v,height=.27,color=col)
        l.text(v+.32,y+.158*(1-2*j),f'{v:.1f}',va='center',weight='bold',size=10,color=col)
    p=b.loc['net_benefit']
    lo,hi,v=p.lower,p.upper,p.estimate
    r.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',ms=7,linewidth=2,capsize=4,color=ink)
    r.text(v,y+.185,f'{v:+.1f}',ha='center',va='bottom',weight='bold',size=11)
for ax in (l,r):
    ax.set_ylim(-.5,3.54);ax.grid(axis='x',color='#d9e3ed',lw=.8);ax.set_axisbelow(True)
    ax.axhline(1.5,color='#c4d2de',lw=1)
    ax.tick_params(length=0,pad=7)
    for sp in ax.spines.values():sp.set_visible(False)
l.set_yticks([3,2,1,0],names);l.set_xlim(0,20);l.set_xticks([0,5,10,15,20])
l.legend(handles=[Line2D([],[],lw=8,color=c,label=s) for s,c in [('Cost of waiting','#A44B13'),('Saved by readings','#007675')]],loc='lower center',bbox_to_anchor=(.5,1.005),frameon=False,ncol=2,fontsize=10.4,handlelength=1.2,columnspacing=1.4)
r.set_xlim(-14,10);r.set_xticks([-12,-8,-4,0,4,8]);r.set_yticks([])
r.axvline(0,color='#567387',lw=1.3);r.set_title('Net cycles saved by waiting',loc='center',weight='bold',pad=9,fontsize=11.5)
r.set_xlabel('Negative favors deciding before decoding',size=10.2,labelpad=8)
l.set_xlabel('Cycles per 100 baseline cycles',size=10.2,labelpad=8)
fig.text(.032,.062,'Each row averages four channels. Lines show paired 95% bootstrap intervals. Both policies also test before joint detection.',size=10)
fig.savefig('Decoder_Readings.png',dpi=180)

