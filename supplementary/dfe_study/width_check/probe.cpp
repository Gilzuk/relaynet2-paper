// Online receivers of implementation.cpp for any window and hidden width, with a read-only diagnostic:
// lin[t] = sum_j v_j r_j, the linear rule with the same weights. H=1 with act=2 is the linear DFE (NLMS).
// act: 1 tanh, 0 identity (twin), 2 linear DFE.
#include <cmath>
#include <complex>
#include <vector>
using C=std::complex<double>;
extern "C" void probe(int n,int S,int B,int F,int H,int act,double mu,const double*W0,const double*v0,
                      const C*y,const double*pilot,double*d,double*score,double*lin){
 const int D=2*S+F;
 std::vector<double> W(W0,W0+H*D),v(v0,v0+H),x(D),a(H),g(H);
 for(int t=0;t<n;t++){
  for(int i=0;i<S;i++){int l=t+i-B;C z=(l<0||l>=n)?C(0):y[l];x[2*i]=z.real();x[2*i+1]=z.imag();}
  for(int i=0;i<F;i++){int l=t-i-1;x[2*S+i]=l<0?0:(pilot[l]!=0?pilot[l]:d[l]);}
  double E=.01;for(int i=0;i<D;i++)E+=x[i]*x[i];
  double q=0,L=0,norm=.01;
  for(int j=0;j<H;j++){
   const double*w=&W[j*D];double r=0;for(int i=0;i<D;i++)r+=w[i]*x[i];
   if(act==2){q=L=r;g[j]=1;norm=E;continue;}
   a[j]=act?std::tanh(r):r;q+=a[j]*v[j];L+=r*v[j];g[j]=act?v[j]*(1-a[j]*a[j]):v[j];
   norm+=g[j]*g[j]*(E-.01)+a[j]*a[j];
  }
  score[t]=q;lin[t]=L;d[t]=q>=0?1:-1;
  double target=pilot[t],step=.5;if(target==0){step=mu;target=d[t];}
  double eta=step*(target-q)/norm;
  for(int j=0;j<H;j++){double c=eta*g[j],*w=&W[j*D];for(int i=0;i<D;i++)w[i]+=c*x[i];if(act!=2)v[j]+=eta*a[j];}
 }
}
