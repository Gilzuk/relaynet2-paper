from pathlib import Path
import csv,statistics,subprocess,sys
D=Path(__file__).resolve().parent
s=(D/'main.tex').read_text()
def rows(name):
    with open(D/'results'/(name+'.csv'),newline='') as f:return list(csv.DictReader(f))
mean=statistics.mean
t=subprocess.check_output([sys.executable,'table5.py'],cwd=D/'table_data',text=True)
assert t.strip() in s
assert 75<=len(s.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0].split())<=100
channels=rows('channels')
assert sum(int(z['n']) for z in channels)==56000 and sum(int(z['any_false_crc']) for z in channels)==0
for w,label,arm,save,calc,stress in [('rc','RedCap','early',41.4,.019,36.9),('nb','NB-IoT','informed',34.,.138,30.7)]:
    z=[u for u in channels if u['receiver']==w and u['n']=='6000']
    assert len(z)==4 and all((float(r['informed'])<float(r['early']))==(w=='nb') for r in z)
    vals={u['metric']:u for u in rows('summary') if u['receiver']==w}
    for metric,a,b in [('delay_cost','masked','early'),('readout_benefit','masked','informed'),('net_benefit','early','informed')]:
        effect=mean(100*(float(r[a])-float(r[b]))/float(r['early']) for r in z)
        assert abs(effect-float(vals[metric]['estimate']))<1e-8
    net=vals['net_benefit']
    line=label+' & %.2f & %.2f & $%+.2f$ & $[%+.2f,%+.2f]$'%(float(vals['delay_cost']['estimate']),float(vals['readout_benefit']['estimate']),float(net['estimate']),float(net['low97p5']),float(net['high97p5']))
    assert line in s,line
    a=[q for q in rows('conservative_audit') if q['receiver']==w and q['arm']==arm]
    b=[q for q in a if q['channel'] in {r['channel'] for r in z}]
    saving=lambda q:100*(1-float(q['cycles'])/float(q['full_cycles']))
    assert round(mean(map(saving,b)),1)==save and round(mean(float(q['loss_pp']) for q in b),3)==calc
    assert round(saving(next(q for q in a if q not in b)),1)==stress
    print(line,save,calc,stress)
for name,n in [('fixed_audit',1),('conservative_audit',10)]:
    a=[r for r in rows(name) if r['arm']==dict(rc='early',nb='informed')[r['receiver']]]
    assert len(a)==10 and sum(r['meets']=='True' for r in a)==n
st=[r for r in rows('sweep') if r['group']=='stress' and float(r['x'])!=1]
assert len(st)==16
for name,hits,pct in [('rule',13,.41),('legacy',12,.89),('fixed',11,2.09)]:
    assert sum(int(r[name+'_hit']) for r in st)==hits and round(mean(float(r[name+'_excess']) for r in st),2)==pct
print('Tables II and III, validation aggregates, transfer comparisons and budget checks passed.')
