// The two-unit online receiver NN2 of coded.cpp (129 samples, 100 decisions) and
// smallfactory.cpp (17 samples, 12 decisions), with a read-only diagnostic. lin[t] is the
// score of the linear rule sum_j v_j r_j with the same state; it enters neither the decisions
// nor the updates. With act=0 the tanh is replaced by the identity in the receiver itself
// (the "linear twin": same weights, start, normalization and steps).
#include <cmath>
#include <complex>
using C=std::complex<double>;
template<int S,int B,int F> void probe(int n,int act,const C*y,const double*pilot,double*d,double*score,double*lin){
 constexpr int D=2*S+F,H=2;
 double W[H][D]={},v[H]={},x[D];
 for(int j=0;j<H;j++){v[j]=.5;for(int i=0;i<D;i++)W[j][i]=.01*std::sin((j+1)*(i+1)*1.61803398875);}
 for(int t=0;t<n;t++){
  for(int i=0;i<S;i++){int l=t+i-B;C z=(l<0||l>=n)?C(0):y[l];x[2*i]=z.real();x[2*i+1]=z.imag();}
  for(int i=0;i<F;i++){int l=t-i-1;x[2*S+i]=l<0?0:(pilot[l]!=0?pilot[l]:d[l]);}
  double E=.01;for(double u:x)E+=u*u;
  double q=0,L=0,a[H],g[H],norm=.01;
  for(int j=0;j<H;j++){
   double r=0;for(int i=0;i<D;i++)r+=W[j][i]*x[i];
   a[j]=act?std::tanh(r):r;q+=a[j]*v[j];L+=r*v[j];g[j]=act?v[j]*(1-a[j]*a[j]):v[j];
   norm+=g[j]*g[j]*(E-.01)+a[j]*a[j];
  }
  score[t]=q;lin[t]=L;d[t]=q>=0?1:-1;
  double target=pilot[t],step=.5;
  if(target==0){step=.05;target=d[t];}
  double eta=step*(target-q)/norm;
  for(int j=0;j<H;j++){double c=eta*g[j];for(int i=0;i<D;i++)W[j][i]+=c*x[i];v[j]+=eta*a[j];}
 }
}
extern "C" void probe2(int n,int shortwin,int act,const C*y,const double*p,double*d,double*q,double*l){
 if(shortwin)probe<17,4,12>(n,act,y,p,d,q,l);else probe<129,16,100>(n,act,y,p,d,q,l);
}
