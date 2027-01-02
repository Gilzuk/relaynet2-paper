"""Generate the validation brief from completed CSV files."""
import os
import pandas as pd,numpy as np
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from reportlab.lib.colors import HexColor
D=Path('confirm')
for typ,weight in [('R','Regular'),('B','Bold'),('S','Semibold')]:
    p=Path(os.environ.get('OPEN_SANS_DIR','/usr/share/fonts/truetype/open-sans'))/f'OpenSans-{weight}.ttf'
    pdfmetrics.registerFont(TTFont(typ,str(p)))
c=Canvas(str(D/'Receiver_Validation.pdf'),pagesize=(612,792))
c.setTitle('When should the receiver wait for decoder feedback?')
navy='#142E49';ink='#1B3249';grey='#456074';light='#D6E1E9';sky='#F0F6FA';teal='#007663';amber='#A94014';white='#FFFFFF'
def txt(x,y,s,size=10,font='R',col=ink,align='left'):
    s=str(s); c.setFillColor(HexColor(col));c.setFont(font,size)
    if align=='right':x-=pdfmetrics.stringWidth(s,font,size)
    if align=='center':x-=pdfmetrics.stringWidth(s,font,size)/2
    if x<15 or x+pdfmetrics.stringWidth(s,font,size)>596: print('edge',s)
    c.drawString(x,792-y,s)
def par(y,s,width=530,x=41,size=10.4,lead=14.7,col=ink):
    for line in simpleSplit(s,'R',size,width):
        txt(x,y,line,size,'R',col);y+=lead
    return y
def line(x,y,r,b,col=light,lw=.7):
    c.setLineWidth(lw);c.setStrokeColor(HexColor(col));c.line(x,792-y,r,792-b)
def rect(x,y,w,h,col=sky):
    c.setFillColor(HexColor(col));c.rect(x,792-y-h,w,h,stroke=0,fill=1)
def dot(x,y,r,col):
    c.setFillColor(HexColor(col));c.circle(x,792-y,r,stroke=0,fill=1)
def frame(i,title,lab):
    txt(40,34,'RECEIVER STOPPING     /     '+lab,9,'B',teal)
    txt(572,34,'SIMULATION STUDY     •     0'+str(i)+' / 02',8.8,'S',grey,'right')
    line(40,45,572,45)
    txt(40,79,title,21,'B',navy)
    line(40,749,572,749)
    txt(40,768,'Gil Zukerman     /     Receiver research     /     Validation supplement',8.5,'S',grey)
    txt(572,768,'1 January 2027',8.5,'S',grey,'right')
def tbl(y,rows,xs,h=21,sz=9.6):
    for j,row in enumerate(rows):
        if j==0:rect(40,y,532,h,navy)
        elif j%2==1:rect(40,y,532,h)
        for k,(x,v) in enumerate(zip(xs,row)):
            txt(x,y+h*.68,v,sz if j else sz-.4,'S' if j==0 or k==0 else 'R',ink if j else white,'right' if k else 'left')
        y+=h
    return y
def pm(x,n=2):return f'{x:+.{n}f}'.replace('-','−')
S=pd.read_csv(D/'summary.csv');C=pd.read_csv(D/'channels.csv')
normal=C[C.n==6000]
P=pd.read_csv(D/'predictions.csv');Q=pd.read_csv(D/'sweep.csv')
T=pd.read_csv(D/'transfer.csv')
wname={'rc':'RedCap','nb':'NB-IoT'}
get=lambda w,m:S[(S.receiver==w)&(S.metric==m)].iloc[0]
frame(1,'Is it worth waiting for decoder readings?','MATCHED DELIVERY')
par(105,'The receiver can stop before it begins decoding, or wait for four LDPC iterations in RedCap or one trellis pass in NB-IoT. Both designs can still decline joint detection. Feedback here means internal decoder readings. No radio feedback is sent.')
txt(40,169,'Net cycles saved by waiting',14,'B',navy)
txt(40,187,'Per 100 cycles of the early policy at the same correct delivery rate',10,'R',grey)
L=S[S.metric=='net_benefit'];limit=int(np.ceil(max(abs(L.low97p5.min()),abs(L.high97p5.max()))/3))*3
def axis(v): return 272+v*144/limit
for q in np.linspace(-limit,limit,7):
    x=axis(q);line(x,212,x,290,grey if q==0 else light,1 if q==0 else .6);txt(x,305,f'{q:g}'.replace('-','−'),8.7,'R',grey,'center')
txt(128,205,'Earlier decision saves cycles',8.1,'S',amber);txt(416,205,'Waiting saves cycles',8.1,'S',teal,'right')
txt(564,205,'Net  [97.5% interval]',8.5,'S',grey,'right')
for i,w in enumerate(wname):
    a=get(w,'net_benefit');y=232+39*i;col=amber if a.estimate<0 else teal
    txt(41,y+4,wname[w],10.7,'B',navy)
    line(axis(a.low97p5),y,axis(a.high97p5),y,col,2)
    for t in (a.low97p5,a.high97p5):line(axis(t),y-5,axis(t),y+5,col,1.3)
    dot(axis(a.estimate),y,4.7,col)
    txt(565,y+3.5,f'{pm(a.estimate)}  [{pm(a.low97p5)}, {pm(a.high97p5)}]',9.6,'S',col,'right')
par(327,'Both adjusted intervals exclude zero. The four-channel means favor deciding early for RedCap and waiting for NB-IoT. The intervals use 1,999 paired bootstrap draws with a Bonferroni adjustment for two comparisons.',size=9.2,lead=13,col=grey)
txt(40,378,'What the decoder readings contribute',14,'B',navy)
rows=[['Receiver','Cost of waiting','Saved by readings','Net saved','Wait preferred']]
for w in wname:
    r=[get(w,m).estimate for m in ['delay_cost','readout_benefit','net_benefit']]
    rows.append([wname[w],f'{r[0]:.2f}',f'{r[1]:.2f}',pm(r[2]),f'{sum(normal[normal.receiver==w].net_benefit>0)} of 4'])
tbl(393,rows,[48,225,349,433,560],21,9.5)
par(477,'The third policy waits to the same checkpoint with the decoder readings hidden. Its classifiers were trained with those inputs masked. Waiting cost compares this policy with deciding early. The value of the readings compares it with waiting and using the readings. Both differences use early cycles as the denominator.')
par(539,'RedCap recovered 11.70 of the 16.62 extra cycles spent waiting. NB-IoT recovered 7.75 at an estimated cost of 0.79. These are differences between policies, including any later work they trigger. Even with readings hidden, the receiver knows whether normal decoding has finished.')
rect(40,594,532,134,sky)
txt(52,617,'What the experiment tested',12,'B',navy)
par(637,'48,000 new simulated packets, 6,000 per channel and receiver combination. The receiver estimated offsets from 16 synchronization bursts. The factory draws reuse measured channel positions. Three fitted network seeds and the nominal threshold sets were held fixed.',width=502,x=52,size=9.6,lead=13.7)
par(686,'The target was full processing’s correct delivery rate minus 0.15 percentage points for RedCap or 0.38 for NB-IoT. Each policy mixed existing settings on each test curve to match that target. Page 2 evaluates settings chosen before testing.',width=502,x=52,size=9.6,lead=13.7)
c.showPage()
frame(2,'Do the choices transfer to new conditions?','TRANSFER AND FIXED SETTINGS')
par(104,'Two additional simulated profiles doubled all echo delays of TDL-B100 and EVA, keeping their powers. Each used 4,000 new packets. These are synthetic stress tests. They were excluded from the primary intervals.')
txt(40,158,'Choosing a checkpoint from processor costs',14,'B',navy)
par(180,'For each pair of settings that brackets the target, mix them to match delivery. The resulting cost is F + xD, where F includes other processing and decisions, D counts nominal decoder cycles, and x scales decoder cost. Take the cheapest mixture per channel and choose the lower mean cost on calibration data.')
par(240,'Calibration favored waiting below 0.210× for RedCap and above 0.128× for NB-IoT. We tested the resulting choices at eight other cost ratios on each new profile. Each ratio reuses the same packets.')
rows=[['Choice of location','Correct choices','Mean excess cycles','Worst excess']]
for m,title in [('rule','Cheapest calibration mixture'),('fixed','Fixed by receiver'),('legacy','Earlier single-line estimate')]:
    r=T[(T.group=='stress')&(T.method==m)].iloc[0]
    rows.append([title,f'{r.hits} / {r.cases}',f'{r.mean_excess:.3f}%',f'{r.max_excess:.3f}%'])
tbl(278,rows,[48,334,465,560],20.5,9.6)
par(377,'Excess is relative to the cheaper matched location on that test curve. The fixed choice is early for RedCap and inside for NB-IoT. Choices can differ at ratios where the cost gap is small. The 16 comparisons are dependent.',size=9.3,lead=13,col=grey)
txt(40,428,'Do settings chosen in advance meet the loss budget?',14,'B',navy)
par(450,'The initial settings mix two threshold sets using pooled calibration data. A second, exploratory check uses the cheapest single setting that met the budget on each of the four older synchronization channels. Both checks use the fixed location for each receiver. The table covers the four original profiles on fresh draws.')
rows=[['Receiver and setting','Budget (pp)','Mean loss (pp)','Within budget','Cycles saved']]
for w,arm in [('rc','early'),('nb','informed')]:
    for m,label in [('fixed','Pooled'),('conservative','Conservative')]:
        a=pd.read_csv(D/(m+'_audit.csv'))
        t=a[(a.receiver==w)&(a.arm==arm)&a.channel.isin(normal.channel)]
        assert len(t)==4
        rows.append([wname[w]+'  /  '+label,f'{t.budget_pp.mean():.2f}',f'{t.loss_pp.mean():.3f}',f'{t.meets.sum()} / 4',f'{100*(1-t.cycles/t.full_cycles).mean():.1f}%'])
tbl(506,rows,[48,279,385,480,561],20.5,9.5)
par(628,'Loss and cycle savings are relative to full processing. Loss is in percentage points (pp). On the two additional stress profiles, the conservative settings also met both budgets, saving 36.9% in RedCap and 30.7% in NB-IoT. Observed compliance cannot guarantee future delivery.',size=9.4,lead=13.1,col=grey)
line(40,676,572,676)
par(697,'The model charges decision computation and receiver kernels. It excludes synchronization and offline training. These estimates do not establish device energy or real-time operation. The archive includes packet outcomes, frozen settings, tests and a per-channel breakdown.',size=9.5,lead=13.2,col=grey)
c.showPage()
c.save()
