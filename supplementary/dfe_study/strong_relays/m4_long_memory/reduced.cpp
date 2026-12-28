#include <cmath>
#include <algorithm>
#include <vector>
// Trellis with 2^(K-1) states on a table of 2^L averages: the symbols older than the state come from the history of each survivor
// (delayed decision-feedback sequence estimation). K = L is the full trellis of ../m1_pilot_selector/scripts/receivers.cpp.
extern "C" void reduced(int n,int P,int L,int K,int lag,const double*z,const double*s,const double*mu0,double step,double*d){
 const int J=1<<L,S=1<<(K-1),M=J-1; std::vector<double> mu(mu0,mu0+J),cost(S,1e30),f(S); std::vector<unsigned> path(S,0),p(S);
 auto upd=[&](int j,double y){mu[j]+=step*(y-mu[j]);mu[M^j]=-mu[j];};
 unsigned h=0; for(int k=0;k<P;k++){h=(h<<1)|(s[k]>0);d[k]=s[k];if(k>=L-1)upd(h&M,z[k]);}
 cost[h&(S-1)]=0;path[h&(S-1)]=h;
 for(int t=P;t<n;t++){
  for(int q=0;q<S;q++){int a=q>>1,b=a|(S>>1);unsigned x=(path[a]<<1)|(q&1),y=(path[b]<<1)|(q&1);
   double e=z[t]-mu[x&M],g=z[t]-mu[y&M],u=cost[a]+e*e,v=cost[b]+g*g; if(v<u){f[q]=v;p[q]=y;}else{f[q]=u;p[q]=x;}}
  cost.swap(f);path.swap(p);int best=std::min_element(cost.begin(),cost.end())-cost.begin(),i=t-lag;
  if(i>=P){d[i]=(path[best]>>lag)&1?1:-1;int j=0;for(int l=L-1;l>=0;l--)j=2*j+(d[i-l]>0);upd(j,z[i]);}
  if(t==n-1)for(int l=0;l<lag&&t-l>=P;l++)d[t-l]=(path[best]>>l)&1?1:-1;
 }
}
