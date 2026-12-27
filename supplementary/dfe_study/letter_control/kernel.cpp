// One tanh layer, linear output, two past decisions fed back; linear DFE with act=2.
// act: 1 tanh, 0 identity, 2 linear. m0 = 0 and m1 = 0 keep the weights frozen.
#include <cmath>
#include <vector>
extern "C" void run(int n,int P,int from,int H,int act,int cal,double m0,double m1,const double*W0,const double*v0,
                    const double*B,const double*z,const double*s,long*out,double*save,int ns){
 const int D=13;double x[D]__attribute__((aligned(64)));
 std::vector<double> W(W0,W0+H*D),v(v0,v0+H),a(H),g(H),t(n,1.);
 auto load=[&](int i){for(int r=0;r<11;r++)x[r]=z[i+r-5];x[11]=t[i-1];x[12]=t[i-2];};
 auto resp=[&](){for(int j=0;j<H;j++){double r=0;const double*w=&W[j*D];for(int k=0;k<D;k++)r+=w[k]*x[k];a[j]=r;}};
 if(P)for(int i=0;i<5;i++)t[i]=s[i];
 if(cal){double c=0,e=1e-12;for(int i=5;i<P;i++)t[i]=s[i];
  for(int i=5;i<P;i++){load(i);resp();double q=0;for(int j=0;j<H;j++)q+=v[j]*(act==1?std::tanh(a[j]):a[j]);c+=q*s[i];e+=q*q;}
  for(auto&u:v)u*=c/e;}
 // out: errors, scored, differs small-signal, differs B, network right when B differs
 double q=0,last=1,sg=0;int k=0;for(int i=0;i<n;i++)sg+=z[i]*s[i];sg=sg>=0?1:-1; // sign left by the phase estimate
 for(int i=5;i<n-5;i++){
  load(i);resp();double L=0,b=0,E=.01,norm=.01;q=0;
  for(int r=0;r<D;r++){E+=x[r]*x[r];if(B)b+=B[r]*x[r];}
  if(act==2){q=L=a[0];g[0]=1;norm=E;}
  else for(int j=0;j<H;j++){L+=v[j]*a[j];if(act==1)a[j]=std::tanh(a[j]);q+=v[j]*a[j];
   g[j]=act==1?v[j]*(1-a[j]*a[j]):v[j];norm+=g[j]*g[j]*(E-.01)+a[j]*a[j];}
  double d=q>=0?1:-1;bool pil=i<P;
  if(i>=from){
   if(save&&k<ns){for(int r=0;r<D;r++)save[k*(D+1)+r]=x[r];save[k*(D+1)+D]=d;k++;}
   out[0]+=d*last!=s[i]*s[i-1];out[1]++;out[2]+=d!=(L>=0?1:-1);
   if(B){int o=d!=(b>=0?1:-1);out[3]+=o;out[4]+=o&&d==s[i]*sg;}
  }
  t[i]=pil?s[i]:d;last=t[i];
  double m=pil?m0:m1;if(m==0)continue;
  double e=m*(t[i]-q)/norm;
  for(int j=0;j<H;j++){double c=e*g[j];double*w=&W[j*D];for(int r=0;r<D;r++)w[r]+=c*x[r];if(act!=2)v[j]+=e*a[j];}
 }
}
