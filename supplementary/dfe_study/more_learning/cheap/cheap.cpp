// corr: small correction of existing scores. Inputs q0[t-A..t+A], soft tentative symbols u[t-Fp..t-1], u[t+1..t+G]; normalized LMS, update every U-th payload symbol.
// full: second look of ../second.cpp with the update every U-th payload symbol.
#include <cmath>
#include <complex>
#include <vector>
using C=std::complex<double>;
static inline double lms(int D,double*w,const double*x,double pil,double mu,bool up){double r=0;for(int i=0;i<D;i++)r+=w[i]*x[i];if(!up)return r;double E=.01;for(int i=0;i<D;i++)E+=x[i]*x[i];double g=pil,s=.5;if(g==0){g=r>=0?1:-1;s=mu;}s*=(g-r)/E;for(int i=0;i<D;i++)w[i]+=s*x[i];return r;}
extern "C" void corr(int n,int P,int A,int Fp,int G,int U,double mup,double mu,const double*q0,const double*pilot,const double*u,double*q){
 const int D=2*A+1+Fp+G;std::vector<double>w(D),x(D);w[A]=1;
 for(int t=0;t<n;t++){int k=0;for(int i=-A;i<=A;i++)x[k++]=(t+i<0||t+i>=n)?0:q0[t+i];for(int i=1;i<=Fp;i++)x[k++]=t-i<0?0:u[t-i];for(int i=1;i<=G;i++)x[k++]=t+i>=n?0:u[t+i];
  double r=0;for(int i=0;i<D;i++)r+=w[i]*x[i];q[t]=r;if(t>=P&&t%U)continue;double E=.01;for(int i=0;i<D;i++)E+=x[i]*x[i];double g=pilot[t],s=mup;if(g==0){g=r>=0?1:-1;s=mu;}s*=(g-r)/E;for(int i=0;i<D;i++)w[i]+=s*x[i];}
}
extern "C" void full(int n,int S,int B,int F,int G,int U,double mu,const C*y,const double*pilot,const double*u,double*q){
 const int D=2*S+F+G;std::vector<double>w(D),x(D);
 for(int t=0;t<n;t++){for(int i=0;i<S;i++){int l=t+i-B;C z=(l<0||l>=n)?C(0):y[l];x[2*i]=z.real();x[2*i+1]=z.imag();}for(int i=0;i<F;i++)x[2*S+i]=t-i-1<0?0:u[t-i-1];for(int i=0;i<G;i++)x[2*S+F+i]=t+i+1>=n?0:u[t+i+1];
  q[t]=lms(D,w.data(),x.data(),pilot[t],mu,pilot[t]!=0||t%U==0);}
}
// First look (linear DFE) that keeps its weights at P-404 and at every frame start; and a second look over [t0,t1) that starts from given DFE weights.
extern "C" void first(int n,int S,int B,int F,int P,int nf,double mu,const C*y,const double*pilot,double*q,double*snap){
 const int D=2*S+F;std::vector<double>w(D),x(D),d(n);
 for(int t=0;t<n;t++){int f=(t-P+404);if(f>=0&&f%404==0&&f/404<nf+1)for(int i=0;i<D;i++)snap[f/404*D+i]=w[i];
  for(int i=0;i<S;i++){int l=t+i-B;C z=(l<0||l>=n)?C(0):y[l];x[2*i]=z.real();x[2*i+1]=z.imag();}for(int i=0;i<F;i++){int l=t-i-1;x[2*S+i]=l<0?0:(pilot[l]!=0?pilot[l]:d[l]);}
  q[t]=lms(D,w.data(),x.data(),pilot[t],mu,true);d[t]=q[t]>=0?1:-1;}
}
extern "C" void relook(int n,int S,int B,int F,int G,double mu,int t0,int t1,const double*w0,const C*y,const double*pilot,const double*u,double*q){
 const int D=2*S+F+G;std::vector<double>w(D),x(D);for(int i=0;i<2*S+F;i++)w[i]=w0[i];
 for(int t=t0;t<t1;t++){for(int i=0;i<S;i++){int l=t+i-B;C z=(l<0||l>=n)?C(0):y[l];x[2*i]=z.real();x[2*i+1]=z.imag();}for(int i=0;i<F;i++)x[2*S+i]=t-i-1<0?0:u[t-i-1];for(int i=0;i<G;i++)x[2*S+F+i]=t+i+1>=n?0:u[t+i+1];
  q[t]=lms(D,w.data(),x.data(),pilot[t],mu,true);}
}
