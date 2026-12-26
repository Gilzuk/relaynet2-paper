// Generic pieces: online training of a tanh network, frozen DFE, reduced-state trellis. Double precision.
#include <cmath>
#include <vector>
#include <algorithm>
extern "C" {
// rule 1 normalized gradient, 3 Adam; tanh output, squared error
void train(long N,int D,int H,const double*X,const double*Y,const long*o,int rule,double mu,double*W,double*v,double*m,double*s,double*T){
 std::vector<double>a(H),g(H),G(H*D+H);double b1=std::pow(.9,*T),b2=std::pow(.999,*T);
 for(long k=0;k<N;k++){long i=o?o[k]:k;const double*x=X+D*i;double E=0,q=0,no=.01;for(int r=0;r<D;r++)E+=x[r]*x[r];
  for(int j=0;j<H;j++){double z=0;const double*w=W+j*D;for(int r=0;r<D;r++)z+=w[r]*x[r];a[j]=z;}
  double*A=a.data();
  #pragma omp simd
  for(int j=0;j<H;j++)A[j]=std::tanh(A[j]);
  for(int j=0;j<H;j++){q+=v[j]*a[j];g[j]=v[j]*(1-a[j]*a[j]);no+=g[j]*g[j]*E+a[j]*a[j];}
  double p=std::tanh(q),e=(Y[i]-p)*(1-p*p);
  if(rule==1){e*=mu/no;for(int j=0;j<H;j++){double c=e*g[j];double*w=W+j*D;for(int r=0;r<D;r++)w[r]+=c*x[r];v[j]+=e*a[j];}continue;}
  for(int j=0;j<H;j++){double c=-2*e*g[j];for(int r=0;r<D;r++)G[j*D+r]=c*x[r];G[H*D+j]=-2*e*a[j];}
  b1*=.9;b2*=.999;double AA=mu/(1-b1),B=1/(1-b2);
  auto up=[&](double*w,int n,int f){double*M=m+f,*S=s+f,*g=G.data()+f;for(int r=0;r<n;r++){M[r]=.9*M[r]+.1*g[r];S[r]=.999*S[r]+.001*g[r]*g[r];w[r]-=AA*M[r]/(std::sqrt(S[r]*B)+1e-8);}};
  up(W,H*D,0);up(v,H,H*D);}
 *T+=N;}
// decisions t for k in [from,n-5); t[0..from) must hold known symbols. H=0: linear with weights W
void dfe(long n,long from,int F,int H,const double*W,const double*v,const double*z,double*t){
 int D=11+F;std::vector<double>x(D);
 for(long i=from;i<n-5;i++){for(int r=0;r<11;r++)x[r]=z[i+r-5];for(int r=0;r<F;r++)x[11+r]=t[i-1-r];double q=0;
  if(!H)for(int r=0;r<D;r++)q+=W[r]*x[r];
  for(int j=0;j<H;j++){double a=0;for(int r=0;r<D;r++)a+=W[j*D+r]*x[r];q+=v[j]*std::tanh(a);}
  t[i]=q>=0?1:-1;}}
// 2^m states; branch value = cell mean of (s_k..s_{k-m}) + tail taps on older symbols of the survivor + AR(p) prediction of its residual.
// Cell bit j set if s_{k-j}=+1. Decision lag 5.
void trellis(long n,long from,int m,int Tn,int p,const double*mean,const double*tail,const double*ar,double clip,const double*z,double*t){
 const int S=1<<m,Q=32;std::vector<double>h(S*Q),e(S*Q),h2,e2,c(S,1e9),c2(S);
 int s0=0;for(int j=0;j<m;j++)s0|=(t[from-1-j]>0)<<j;c[s0]=0;
 for(int s=0;s<S;s++)for(int j=0;j<Q;j++){h[s*Q+j]=t[from-1-j];e[s*Q+j]=0;}
 h2=h;e2=e;
 for(long k=from;k<n;k++){
  for(int ns=0;ns<S;ns++){int b=ns&1;double best=1e18,br=0;int bs=0;
   for(int u=0;u<2;u++){int ps=(ns>>1)|(u<<(m-1));int cell=(ps<<1)|b;const double*H=&h[ps*Q],*R=&e[ps*Q];double y=mean[cell];
    for(int r=0;r<Tn;r++)y+=tail[r]*H[m+r];double res=z[k]-y,w=res;for(int r=0;r<p;r++)w-=ar[r]*R[r];
    double C=c[ps]+std::min(w*w,clip);if(C<best){best=C;bs=ps;br=res;}}
   c2[ns]=best;std::copy(&h[bs*Q],&h[bs*Q]+Q-1,&h2[ns*Q]+1);h2[ns*Q]=b?1:-1;std::copy(&e[bs*Q],&e[bs*Q]+Q-1,&e2[ns*Q]+1);e2[ns*Q]=br;}
  int a=std::min_element(c2.begin(),c2.end())-c2.begin();double lo=c2[a];for(int s=0;s<S;s++)c[s]=c2[s]-lo;h.swap(h2);e.swap(e2);
  if(k-5>=from)t[k-5]=h[a*Q+5];}}
}
