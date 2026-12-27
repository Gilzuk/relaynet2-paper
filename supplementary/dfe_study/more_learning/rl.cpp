// Linear DFE whose payload step is chosen every T symbols by a policy: 5 inputs, h tanh units, sigmoid onto [.0125,.6] in log scale. h=0: constant step th[0].
#include <cmath>
#include <complex>
#include <vector>
using C=std::complex<double>;
extern "C" int rl(int n,int S,int B,int F,int P,int T,int h,const double*th,const C*y,const double*pilot,const double*truth,double*q,double*mus){
 const int D=2*S+F;std::vector<double> w(D),x(D),d(n);double e1=0,e2=0,lng=0,cur=.1;int cnt=0,bad=0;double prev=-2,lm=std::log(.1);
 for(int t=0;t<n;t++){
  for(int i=0;i<S;i++){int l=t+i-B;C z=(l<0||l>=n)?C(0):y[l];x[2*i]=z.real();x[2*i+1]=z.imag();}
  for(int i=0;i<F;i++){int l=t-i-1;x[2*S+i]=l<0?0:(pilot[l]!=0?pilot[l]:d[l]);}
  if(t>=P-T*2&&(t-P)%T==0){double a=std::log(e1/std::max(cnt,1)+1e-4),in[5]={a+2,prev+2,(a-prev),lng+2,lm+2};if(t>=P){
    if(!h)cur=th[0];else{double o=th[0];const double*W=th+1;for(int j=0;j<h;j++){double z=W[j*7+5];for(int i=0;i<5;i++)z+=W[j*7+i]*in[i];o+=W[j*7+6]*std::tanh(z);}cur=.0125*std::pow(48.,1/(1+std::exp(-o)));}
    lm=std::log(cur);mus[(t-P)/T]=cur;}
   lng=prev==-2?a:.8*lng+.2*a;prev=a;e1=0;cnt=0;}
  double E=.01,r=0;for(int i=0;i<D;i++){E+=x[i]*x[i];r+=w[i]*x[i];}
  q[t]=r;d[t]=r>=0?1:-1;double g=pilot[t],s=.5;if(g==0){g=d[t];s=cur;bad+=d[t]!=truth[t];}
  e1+=(g-r)*(g-r);cnt++;s*=(g-r)/E;for(int i=0;i<D;i++)w[i]+=s*x[i];
 }return bad;
}
