#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
typedef std::vector<double> V;
// Branch value f(w.s): w has L weights, f is an odd curve on G+1 points over [0,umax], linear in between.
struct Curve{const double*f;int G;double umax;
 double operator()(double u,double*slope)const{double a=std::fabs(u)/umax*G;int i=std::min((int)a,G-1);double r=std::min(a-i,1.),k=f[i+1]-f[i];if(slope)*slope=k*G/umax;double v=f[i]+r*k;return u<0?-v:v;}};
// Trellis with 2^(K-1) states; older symbols come from each survivor. NLMS on w: known symbols first, then its own decisions.
extern "C" void curve_trellis(int n,int P,int L,int K,int lag,const double*z,const double*s,const double*w0,const double*f,int G,double umax,double step,double*d){
 const int S=1<<(K-1);V w(w0,w0+L),cost(S,1e30),c2(S);std::vector<uint64_t> path(S,0),p2(S);Curve F{f,G,umax};
 auto upd=[&](int i){double u=0,g;for(int l=0;l<L;l++)u+=w[l]*d[i-l];double e=z[i]-F(u,&g),q=step*e*g/L;for(int l=0;l<L;l++)w[l]+=q*d[i-l];};
 uint64_t h=0;for(int k=0;k<P;k++){h=(h<<1)|(s[k]>0);d[k]=s[k];if(k>=L-1&&step>0)upd(k);}
 cost[h&(S-1)]=0;path[h&(S-1)]=h;
 for(int t=P;t<n;t++){
  std::fill(c2.begin(),c2.end(),1e300);
  for(int a=0;a<S;a++){if(cost[a]>=1e30)continue;double r=0;for(int l=1;l<L;l++)r+=((path[a]>>(l-1))&1)?w[l]:-w[l];
   for(int b=0;b<2;b++){double e=z[t]-F(r+(b?w[0]:-w[0]),nullptr),c=cost[a]+e*e;int q=((a<<1)|b)&(S-1);if(c<c2[q]){c2[q]=c;p2[q]=(path[a]<<1)|b;}}}
  for(int q=0;q<S;q++)if(c2[q]>1e30)c2[q]=1e30;
  cost.swap(c2);path.swap(p2);int m=std::min_element(cost.begin(),cost.end())-cost.begin(),i=t-lag;
  if(i>=P){d[i]=(path[m]>>lag)&1?1:-1;if(step>0)upd(i);}
  if(t==n-1)for(int l=0;l<lag&&t-l>=P;l++)d[t-l]=(path[m]>>l)&1?1:-1;
 }
}
// Learned DFE whose two layers both adapt (normalized gradient step).
extern "C" void ndfe_all(int n,int P,int F,int H,const double*z,const double*s,const double*U0,const double*V0,double step,double*d){
 const int D=11+F;V U(U0,U0+D*H),v(V0,V0+H),a(H),x(D),g(H);
 for(int k=0;k<n;k++){
  double X=0;for(int r=0;r<11;r++){int i=k+r-5;x[r]=(i>=0&&i<n)?z[i]:0;}for(int r=0;r<F;r++)x[11+r]=k-1-r>=0?d[k-1-r]:1;for(double q:x)X+=q*q;
  std::fill(a.begin(),a.end(),0.);for(int r=0;r<D;r++)for(int h=0;h<H;h++)a[h]+=x[r]*U[r*H+h];
  double o=0,E=.01;for(int h=0;h<H;h++){a[h]=std::tanh(a[h]);o+=a[h]*v[h];g[h]=v[h]*(1-a[h]*a[h]);E+=a[h]*a[h]+g[h]*g[h]*X;}
  o=std::tanh(o);d[k]=k<P?s[k]:(o>=0?1:-1);
  if(step>0){double q=step*(d[k]-o)*(1-o*o)/E;for(int r=0;r<D;r++)for(int h=0;h<H;h++)U[r*H+h]+=q*g[h]*x[r];for(int h=0;h<H;h++)v[h]+=q*a[h];}
 }
}
