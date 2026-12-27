// Online receivers of ../width_check/probe.cpp with three additions, for the linear DFE and the networks alike:
//  out: 0 linear output, 1 tanh output with squared error, 2 tanh output with logistic loss (3: linear DFE, one unit without tanh)
//  K extra shuffled passes over the known symbols before the first payload symbol (known symbols as feedback)
//  R replayed updates per payload symbol, drawn from the last M symbols (own decisions as targets once the pilots are over)
// K=0, R=0, out=0 or 3 is probe.cpp. Scores are taken before the output tanh.
#include <cmath>
#include <complex>
#include <vector>
#include <random>
using C=std::complex<double>;
extern "C" void learn(int n,int S,int B,int F,int H,int out,int P,int K,int R,int M,double mup,double mu,double mur,const double*W0,const double*v0,
                      const C*y,const double*pilot,double*d,double*score,double*lin,long seed){
 const int D=2*S+F;std::vector<double> W(W0,W0+H*D),v(v0,v0+H),a(H),g(H),X((size_t)n*D);std::mt19937_64 rng(seed);
 bool dfe=out==3;double q,L;
 auto fwd=[&](const double*x){q=L=0;for(int j=0;j<H;j++){const double*w=&W[j*D];double r=0;for(int i=0;i<D;i++)r+=w[i]*x[i];if(dfe){q=L=r;}else{a[j]=std::tanh(r);q+=a[j]*v[j];L+=r*v[j];}}};
 auto upd=[&](const double*x,double target,double step){double E=0;for(int i=0;i<D;i++)E+=x[i]*x[i];double norm=.01;
  if(dfe){g[0]=1;norm+=E;}else for(int j=0;j<H;j++){g[j]=v[j]*(1-a[j]*a[j]);norm+=g[j]*g[j]*E+a[j]*a[j];}
  double p=(out==1||out==2)?std::tanh(q):q,e=target-p;if(out==1)e*=1-p*p;e*=step/norm;
  for(int j=0;j<H;j++){double c=e*g[j],*w=&W[j*D];for(int i=0;i<D;i++)w[i]+=c*x[i];if(!dfe)v[j]+=e*a[j];}};
 for(int t=0;t<n;t++){double*x=&X[(size_t)t*D];
  for(int i=0;i<S;i++){int l=t+i-B;C z=(l<0||l>=n)?C(0):y[l];x[2*i]=z.real();x[2*i+1]=z.imag();}
  for(int i=0;i<F;i++){int l=t-i-1;x[2*S+i]=l<0?0:(pilot[l]!=0?pilot[l]:d[l]);}
  if(t==P&&K){int m=P-(S-1-B);std::vector<int>o(m);for(int i=0;i<m;i++)o[i]=i;
   for(int k=0;k<K;k++){for(int i=m-1;i>0;i--)std::swap(o[i],o[rng()%(i+1)]);for(int i:o){const double*u=&X[(size_t)i*D];fwd(u);upd(u,pilot[i],mup);}}}
  fwd(x);score[t]=q;lin[t]=L;d[t]=q>=0?1:-1;bool kn=pilot[t]!=0;upd(x,kn?pilot[t]:d[t],kn?.5:mu);
  if(!kn)for(int r=0;r<R;r++){int i=t-1-(int)(rng()%std::min(M,t));const double*u=&X[(size_t)i*D];fwd(u);upd(u,pilot[i]!=0?pilot[i]:d[i],mur);}
 }
}
