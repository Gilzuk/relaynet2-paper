// One pass over N examples. rule: 0 linear, 1 tanh, 2 logistic, 3 Adam (state m, s, step count t). H = 12.
#include <cmath>
extern "C" void pass(long N,const double*X,const double*Y,const long*o,int rule,double mu,double*W,double*v,double*m,double*s,double*T){
 const int D=13,H=12;double a[16]__attribute__((aligned(64)))={},g[16],G[168];
 double b1=std::pow(.9,*T),b2=std::pow(.999,*T);
 for(long k=0;k<N;k++){
  long i=o?o[k]:k;const double*x=X+D*i;double E=0,q=0,norm=.01;
  for(int r=0;r<D;r++)E+=x[r]*x[r];
  for(int j=0;j<H;j++){double z=0;const double*w=W+j*D;for(int r=0;r<D;r++)z+=w[r]*x[r];a[j]=z;}
  #pragma omp simd
  for(int j=0;j<12;j++)a[j]=std::tanh(a[j]);
  for(int j=0;j<H;j++)q+=v[j]*a[j];
  for(int j=0;j<H;j++){g[j]=v[j]*(1-a[j]*a[j]);norm+=g[j]*g[j]*E+a[j]*a[j];}
  double p=rule?std::tanh(q):q,e=Y[i]-p;if(rule==1||rule==3)e*=1-p*p;
  if(rule<3){e*=mu/norm;
   for(int j=0;j<H;j++){double c=e*g[j];double*w=W+j*D;for(int r=0;r<D;r++)w[r]+=c*x[r];v[j]+=e*a[j];}continue;}
  for(int j=0;j<H;j++){double c=-2*e*g[j];for(int r=0;r<D;r++)G[j*D+r]=c*x[r];G[H*D+j]=-2*e*a[j];}
  b1*=.9;b2*=.999;double A=mu/(1-b1),B=1/(1-b2);
  auto up=[&](double*w,int n,int f){for(int r=0;r<n;r++){m[f+r]=.9*m[f+r]+.1*G[f+r];s[f+r]=.999*s[f+r]+.001*G[f+r]*G[f+r];w[r]-=A*m[f+r]/(std::sqrt(s[f+r]*B)+1e-8);}};
  up(W,H*D,0);up(v,H,H*D);
 }
 *T+=N;
}
