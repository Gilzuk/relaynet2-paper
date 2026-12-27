// Second linear look: NLMS over the received window and tentative symbols u on both sides (F before, G after), never u[t] itself. Known symbols train it, then its own decisions.
#include <cmath>
#include <complex>
#include <vector>
using C=std::complex<double>;
extern "C" void second(int n,int S,int B,int F,int G,double mu,const C*y,const double*pilot,const double*u,double*q){
 const int D=2*S+F+G;std::vector<double> w(D),x(D);
 for(int t=0;t<n;t++){
  for(int i=0;i<S;i++){int l=t+i-B;C z=(l<0||l>=n)?C(0):y[l];x[2*i]=z.real();x[2*i+1]=z.imag();}
  for(int i=0;i<F;i++)x[2*S+i]=t-i-1<0?0:u[t-i-1];
  for(int i=0;i<G;i++)x[2*S+F+i]=t+i+1>=n?0:u[t+i+1];
  double E=.01,r=0;for(int i=0;i<D;i++){E+=x[i]*x[i];r+=w[i]*x[i];}
  q[t]=r;double g=pilot[t],s=.5;if(g==0){g=r>=0?1:-1;s=mu;}
  s*=(g-r)/E;for(int i=0;i<D;i++)w[i]+=s*x[i];
 }
}
