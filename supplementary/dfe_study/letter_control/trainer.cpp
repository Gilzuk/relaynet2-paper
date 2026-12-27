// One pass of the online rule over N examples in the given order, true targets.
#include <cmath>
extern "C" void pass(long N,const double*X,const double*Y,const long*o,int H,double mu,double*W,double*v){
 const int D=13;double a[16]__attribute__((aligned(64)))={},g[16]; // H <= 12
 for(long k=0;k<N;k++){
  const double*x=X+D*(o?o[k]:k);double E=0,q=0,norm=.01;
  for(int r=0;r<D;r++)E+=x[r]*x[r];
  for(int j=0;j<H;j++){double s=0;const double*w=W+j*D;for(int r=0;r<D;r++)s+=w[r]*x[r];a[j]=s;}
  #pragma omp simd
  for(int j=0;j<12;j++)a[j]=std::tanh(a[j]);
  for(int j=0;j<H;j++)q+=v[j]*a[j];
  for(int j=0;j<H;j++){g[j]=v[j]*(1-a[j]*a[j]);norm+=g[j]*g[j]*E+a[j]*a[j];}
  double e=mu*(Y[o?o[k]:k]-q)/norm;
  for(int j=0;j<H;j++){double c=e*g[j];double*w=W+j*D;for(int r=0;r<D;r++)w[r]+=c*x[r];v[j]+=e*a[j];}
 }
}
