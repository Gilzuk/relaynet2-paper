// Linear DFE whose feedback part follows 2^(K-1) survivors instead of one decision path (delayed decision-feedback sequence estimation on the output of the
// adaptive feedforward filter). K=1 is the linear DFE of the article. Branch cost: (filter output - symbol)^2. Score of symbol t-lag, lag = K-2: a quarter of
// the difference between the best path costs for -1 and +1, which for K=1 is the filter output itself. NLMS as in the article, on released decisions.
#include <cmath>
#include <complex>
#include <vector>
#include <algorithm>
using C=std::complex<double>;
extern "C" void lt(int n,int S,int B,int F,int K,int P,double mu,const C*y,const double*pilot,double*q){
 const int A=2*S,D=A+F,Q=1<<(K-1),lag=std::max(0,K-2);std::vector<double> w(D),x(D),d(n+F+1,0.),cost(Q,1e30),c2(Q);
 std::vector<float> hist((size_t)Q*F),h2((size_t)Q*F); // hist[a][l]: symbol l+1 steps back on survivor a
 auto fill=[&](int t){for(int i=0;i<S;i++){int l=t+i-B;C z=(l<0||l>=n)?C(0):y[l];x[2*i]=z.real();x[2*i+1]=z.imag();}};
 auto upd=[&](int t,double g,double s){fill(t);for(int i=0;i<F;i++)x[A+i]=t-i-1<0?0:d[t-i-1];double r=0,E=.01;for(int i=0;i<D;i++){r+=w[i]*x[i];E+=x[i]*x[i];}s*=(g-r)/E;for(int i=0;i<D;i++)w[i]+=s*x[i];return r;};
 bool on=false;
 for(int t=0;t<n;t++){
  if(pilot[t]!=0){d[t]=pilot[t];q[t]=upd(t,pilot[t],.5);continue;}
  if(!on){on=true;int st=0;for(int l=0;l<K-1;l++)st|=(d[t-1-l]>0)<<l;cost[st]=0;for(int l=0;l<F;l++)hist[(size_t)st*F+l]=d[t-1-l];}
  fill(t);double u=0;for(int i=0;i<A;i++)u+=w[i]*x[i];
  if(K==1){double r=u;for(int l=0;l<F;l++)r+=w[A+l]*hist[l];q[t]=r;d[t]=r>=0?1:-1;for(int l=F-1;l>0;l--)hist[l]=hist[l-1];hist[0]=d[t];upd(t,d[t],mu);continue;}
  std::fill(c2.begin(),c2.end(),1e300);std::vector<int> from(Q,0);
  for(int a=0;a<Q;a++){if(cost[a]>=1e30)continue;double r=u;const float*h=&hist[(size_t)a*F];for(int l=0;l<F;l++)r+=w[A+l]*h[l];
   for(int b=0;b<2;b++){double e=r-(b?1:-1),c=cost[a]+e*e;int s=((a<<1)|b)&(Q-1);if(c<c2[s]){c2[s]=c;from[s]=a;}}}
  double m=1e300;for(double c:c2)m=std::min(m,c);
  for(int s=0;s<Q;s++){cost[s]=std::min(c2[s]-m,1e30);const float*h=&hist[(size_t)from[s]*F];float*g=&h2[(size_t)s*F];std::copy(h,h+F-1,g+1);g[0]=(s&1)?1:-1;}
  hist.swap(h2);
  auto rel=[&](int l){double c[2]={1e30,1e30};for(int s=0;s<Q;s++)c[(s>>l)&1]=std::min(c[(s>>l)&1],cost[s]);int i=t-l;double v=std::max(-25.,std::min(25.,(c[0]-c[1])/4));if(i>=P&&pilot[i]==0){q[i]=v;d[i]=v>=0?1:-1;return true;}return false;};
  if(rel(lag))upd(t-lag,d[t-lag],mu);
  if(t==n-1||pilot[t+1]!=0)for(int l=0;l<lag;l++)rel(l);
 }
}
