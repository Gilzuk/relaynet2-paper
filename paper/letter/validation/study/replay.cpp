// Cost and success replay. Columns 0:5 pass; 5:10 iterations or closure;
// 10 simple score, 11 joint-entry score, 12:16 joint decoder scores,
// 16:19 continuation scores, 19 flags a packet with any undetected error.
#include <cstdint>
#include <algorithm>
#include <array>
#include <cmath>
#include <cassert>
using namespace std;
struct Outcome{double correct,fixed,decode,gate;};
using row=const uint8_t*;
using th=array<int,4>;
inline Outcome run(row r,bool rc,int mode, const th& t){
    bool full=mode<0, inside=mode==1;
    int a=0,iter=0,starts=0,j=0;
    bool won=false;
    for(int k=0;k<(rc?2:5);k++){
        if(k){
            if(!full){j++;if(k==1 ? r[11]<t[1] : r[14+k]<t[3])break;}
            a++;
        }
        int val=k?r[11+k]:r[10],threshold=k?t[2]:t[0];
        if(!inside&&!full){j++;if(val<threshold)continue;}
        starts++;
        int n=r[5+k];
        if(rc){
            if(inside&&n>4){j++;if(val<threshold){iter+=4;continue;}}
            iter+=n;
        }else if(!n){
            if(inside){j++;if(val<threshold)continue;}
            iter++;
        }
        if(r[k]){won=true;break;}
    }
    double g=won&&!r[19]?1:0;
    if(rc)return {g,82224.8+344595+a*(6378560.+344595),starts*67983.+iter*554794.,full?0.:j*1180.+20000.*(1+a)};
    return {g,13891.7+a*(1043000.+12738.2)+starts*9289.33,starts*131545.+iter*274247.,full?0.:9233.44+j*855.933};
}
inline double obj(Outcome o,double x,double l){return o.fixed+x*o.decode+o.gate-l*o.correct;}
extern "C" void tune(const uint8_t *rows,int n,int rc,int mode,double x,const double *price,int np,int nq,int *grid){
    assert(nq<=63);
    th t={};double best[60];fill_n(best,np,1e100);
    auto total=[&](th u,double l){
        double v=0;for(int i=0;i<n;++i)v+=obj(run(rows+20*i,rc,mode,u),x,l);
        return v;
    };
    for(int h=0;h<2*np;h++){
        int b=h<np?np-1-h:h-np;
        double l=price[b], v=total(t,l);
        if(best[b]<v){copy_n(grid+4*b,4,t.begin());v=best[b];}
        for(int pass=0;pass<15;++pass){
            bool changed=false;
            for(int d=0;d<(rc?3:4);++d){
                // Packet changes only when a threshold crosses an observed score.
                double delta[65]={};
                for(int i=0;i<n;++i){
                    row r=rows+20*i;
                    int lft=d<2?10+d:d==2?12:16;
                    int end=d<2||rc?lft+1:d==2?16:19;
                    uint64_t mask=1;
                    for(int k=lft;k<end;k++)if(r[k]<nq)mask|=uint64_t(1)<<(r[k]+1);
                    th tt=t;double prev=0;
                    while(mask){
                        int u=__builtin_ctzll(mask);mask&=mask-1;
                        tt[d]=u;double y=obj(run(r,rc,mode,tt),x,l);
                        delta[u]+=y-prev;prev=y;
                    }
                }
                double m=0;
                for(int q=0;q<=nq;q++){
                    m+=delta[q];
                    if(m<v-0.01){changed|=(t[d]!=q);t[d]=q;v=m;}
                }
            }
            if(!changed)break;
        }
        best[b]=total(t,l);copy(t.begin(),t.end(),grid+4*b);
    }
}
extern "C" void evaluate(const uint8_t *rows,int n,int rc,int mode,const int *grid,int count,double *output){
    for(int k=0;k<count;k++){
        th t;copy_n(grid+k*4,4,t.begin());
        for(int i=0;i<n;i++){
            auto o=run(rows+20*i,rc,mode,t);
            double* y=output+4*(k*n+i);
            y[0]=o.correct;y[1]=o.fixed;y[2]=o.decode;y[3]=o.gate;
        }
    }
}
