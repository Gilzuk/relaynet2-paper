// Expectation-maximization on a trellis of three binary symbols (Baum-Welch; Kaleh and Vallet 1994), without pilots or examples.
// Branch k=4*s[i-2]+2*s[i-1]+s[i] (bits), complex mean T[k], noise variance V: all estimated from the frame itself.
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#ifndef LANES
#define LANES 16   // starts processed side by side
#endif
constexpr int W=LANES; typedef float F; static inline F sg(int b){return b?1.f:-1.f;}
struct Par{F r[8][W],m[8][W],v[W];}; struct Sta{F n[8][W],r[8][W],m[8][W];};
// soft step: forward-backward for W starts at once; post: probability that s[i]=s[i-1] (first start)
static void soft(const F*y,int n,const Par&p,Sta&st,double*ll,F*post,std::vector<F>&A,std::vector<F>&G){
 A.resize((n+1)*4*W);G.resize((size_t)n*8*W);F iv[W];for(int w=0;w<W;w++)iv[w]=1/p.v[w];for(int j=0;j<4*W;j++)A[j]=.25f;for(int w=0;w<W;w++)ll[w]=0;
 for(int i=0;i<n;i++){F d[8*W],mn[W];const F a=y[2*i],b=y[2*i+1];for(int w=0;w<W;w++)mn[w]=1e30f;
  for(int k=0;k<8;k++)for(int w=0;w<W;w++){F u=a-p.r[k][w],v=b-p.m[k][w];F e=(u*u+v*v)*iv[w];d[k*W+w]=e;mn[w]=std::min(mn[w],e);}
  F*g=&G[(size_t)i*8*W];
#pragma omp simd
  for(int q=0;q<8*W;q++)g[q]=std::exp(mn[q%W]-d[q]);
  F*al=&A[i*4*W],*c=al+4*W,z[W];
  for(int w=0;w<W;w++)z[w]=0;for(int j=0;j<4;j++)for(int w=0;w<W;w++){F q=.5f*(al[(j>>1)*W+w]*g[j*W+w]+al[((j>>1)+2)*W+w]*g[(j+4)*W+w]);c[j*W+w]=q;z[w]+=q;}
  for(int w=0;w<W;w++)z[w]=std::max(z[w],1e-30f);for(int j=0;j<4;j++)for(int w=0;w<W;w++)c[j*W+w]/=z[w];for(int w=0;w<W;w++)ll[w]+=std::log((double)z[w])-mn[w];}
 for(int w=0;w<W;w++)ll[w]-=n*std::log((double)p.v[w]);
 std::memset(&st,0,sizeof st);F B[4][W];for(int j=0;j<4;j++)for(int w=0;w<W;w++)B[j][w]=1;
 for(int i=n-1;i>=0;i--){const F a=y[2*i],b=y[2*i+1];const F*al=&A[i*4*W],*g=&G[(size_t)i*8*W];F N[4][W],q[8][W],z[W],m[W];for(int w=0;w<W;w++)z[w]=m[w]=0;
  for(int s=0;s<4;s++)for(int w=0;w<W;w++){int k=2*s;F e=g[k*W+w]*B[k&3][w],f=g[(k+1)*W+w]*B[(k+1)&3][w];N[s][w]=e+f;q[k][w]=al[s*W+w]*e;q[k+1][w]=al[s*W+w]*f;z[w]+=q[k][w]+q[k+1][w];m[w]=std::max(m[w],e+f);}
  for(int w=0;w<W;w++){z[w]=1/std::max(z[w],1e-30f);m[w]=1/std::max(m[w],1e-30f);}for(int s=0;s<4;s++)for(int w=0;w<W;w++)B[s][w]=N[s][w]*m[w];
  for(int k=0;k<8;k++)for(int w=0;w<W;w++){F e=q[k][w]*z[w];q[k][w]=e;st.n[k][w]+=e;st.r[k][w]+=e*a;st.m[k][w]+=e*b;}
  if(post)post[i]=q[0][0]+q[3][0]+q[4][0]+q[7][0];}}
// hard step: the best sequence instead of probabilities (one start w)
static void hard(const F*y,int n,const Par&p,int w,Sta&st,double*ll,F*post,std::vector<unsigned char>&bk){
 bk.resize(4*n);double d[4]={0,0,0,0},c=0;for(int i=0;i<n;i++){double e[4];for(int j=0;j<4;j++){double x[2];for(int o=0;o<2;o++){int k=4*o+j;double u=y[2*i]-p.r[k][w],v=y[2*i+1]-p.m[k][w];x[o]=d[(j>>1)+2*o]+u*u+v*v;}bk[4*i+j]=x[1]<x[0];e[j]=std::min(x[0],x[1]);}double m=*std::min_element(e,e+4);c+=m;for(int j=0;j<4;j++)d[j]=e[j]-m;}
 for(int k=0;k<8;k++)st.n[k][w]=st.r[k][w]=st.m[k][w]=0;int j=std::min_element(d,d+4)-d;for(int i=n-1;i>=0;i--){int k=4*bk[4*i+j]+j;st.n[k][w]++;st.r[k][w]+=y[2*i];st.m[k][w]+=y[2*i+1];if(post)post[i]=((k>>1)&1)==(k&1);j=k>>1;}ll[w]=-c/p.v[w]-n*std::log((double)p.v[w]);}
// maximization: three complex taps (table=0) or four free complex means with odd symmetry (table=1), and the noise variance
static void maxi(const Sta&s,int table,double yy,int n,Par&p,int w){
 double T[8][2];if(table)for(int k=0;k<8;k++){double q=s.n[k][w]+s.n[7-k][w];if(q<1e-3){T[k][0]=p.r[k][w];T[k][1]=p.m[k][w];continue;}T[k][0]=(s.r[k][w]-s.r[7-k][w])/q;T[k][1]=(s.m[k][w]-s.m[7-k][w])/q;}
 else{double M[3][5]={};for(int k=0;k<8;k++){double v[3]={sg(k&1),sg((k>>1)&1),sg(k>>2)};for(int a=0;a<3;a++){for(int b=0;b<3;b++)M[a][b]+=s.n[k][w]*v[a]*v[b];M[a][3]+=v[a]*s.r[k][w];M[a][4]+=v[a]*s.m[k][w];}}
  for(int a=0;a<3;a++)M[a][a]+=1e-4*n;for(int a=0;a<3;a++)for(int b=0;b<3;b++)if(b!=a){double f=M[b][a]/M[a][a];for(int c=a;c<5;c++)M[b][c]-=f*M[a][c];}
  for(int k=0;k<8;k++){double v[3]={sg(k&1),sg((k>>1)&1),sg(k>>2)};for(int c=0;c<2;c++){T[k][c]=0;for(int a=0;a<3;a++)T[k][c]+=v[a]*M[a][3+c]/M[a][a];}}}
 double e=yy;for(int k=0;k<8;k++){e+=s.n[k][w]*(T[k][0]*T[k][0]+T[k][1]*T[k][1])-2*(T[k][0]*s.r[k][w]+T[k][1]*s.m[k][w]);p.r[k][w]=T[k][0];p.m[k][w]=T[k][1];}p.v[w]=std::max(e/n,1e-3);}
extern "C" {
// starts: K x 6 (three complex taps), scaled to the received power. K starts run it1 steps on the first n1 symbols, the best `keep` (<=16) it2 steps on the frame, the best one it3 steps with free means.
// known: an 8x2 table and variance skip the search. Returns the log-likelihood; T receives the final means and variance (17 numbers).
double em(const double*yd,int n,const double*starts,int K,int n1,int it1,int keep,int it2,int it3,int hardq,const double*known,double*post,double*Tout){
 std::vector<F>y(2*n),A,G,po(n);std::vector<unsigned char>bk;for(int i=0;i<2*n;i++)y[i]=yd[i];n1=std::min(n,n1);double y1=0,yy=0;for(int i=0;i<2*n;i++){yy+=yd[i]*yd[i];if(i<2*n1)y1+=yd[i]*yd[i];}
 Par p;Sta st;double ll[W];auto step=[&](int m,int act,F*q){if(hardq)for(int w=0;w<act;w++)hard(y.data(),m,p,w,st,ll,q,bk);else soft(y.data(),m,p,st,ll,q,A,G);};
 if(known){for(int k=0;k<8;k++)for(int w=0;w<W;w++){p.r[k][w]=known[2*k];p.m[k][w]=known[2*k+1];p.v[w]=known[16];}}
 else{std::vector<std::pair<double,Par>>c;struct One{F r[8],m[8],v;};std::vector<std::pair<double,One>>best;
  for(int b=0;b<K;b+=W){int act=std::min(W,K-b);for(int w=0;w<W;w++){const double*q=starts+6*(b+w%act);double h=0;for(int j=0;j<6;j++)h+=q[j]*q[j];h=std::sqrt(y1/n1/h);for(int k=0;k<8;k++){p.r[k][w]=h*(sg(k&1)*q[0]+sg((k>>1)&1)*q[2]+sg(k>>2)*q[4]);p.m[k][w]=h*(sg(k&1)*q[1]+sg((k>>1)&1)*q[3]+sg(k>>2)*q[5]);}p.v[w]=y1/n1*(hardq?.5:1);}
   for(int t=0;t<it1;t++){step(n1,act,0);for(int w=0;w<act;w++)maxi(st,0,y1,n1,p,w);}step(n1,act,0);
   for(int w=0;w<act;w++){One o;for(int k=0;k<8;k++){o.r[k]=p.r[k][w];o.m[k]=p.m[k][w];}o.v=p.v[w];best.push_back({ll[w],o});}}
  std::stable_sort(best.begin(),best.end(),[](auto&a,auto&b){return a.first>b.first;});keep=std::min({keep,K,W});
  for(int w=0;w<W;w++){auto&o=best[w%keep].second;for(int k=0;k<8;k++){p.r[k][w]=o.r[k];p.m[k][w]=o.m[k];}p.v[w]=o.v;}
  for(int t=0;t<it2;t++){step(n,keep,0);for(int w=0;w<keep;w++)maxi(st,0,yy,n,p,w);}step(n,keep,0);int o=std::max_element(ll,ll+keep)-ll;
  for(int k=0;k<8;k++)for(int w=0;w<W;w++)if(w!=o){p.r[k][w]=p.r[k][o];p.m[k][w]=p.m[k][o];}for(int w=0;w<W;w++)p.v[w]=p.v[o];
  for(int t=0;t<it3;t++){step(n,1,0);maxi(st,1,yy,n,p,0);for(int k=0;k<8;k++)for(int w=1;w<W;w++){p.r[k][w]=p.r[k][0];p.m[k][w]=p.m[k][0];}for(int w=1;w<W;w++)p.v[w]=p.v[0];}}
 step(n,1,po.data());for(int i=0;i<n;i++)post[i]=po[i];if(Tout){for(int k=0;k<8;k++){Tout[2*k]=p.r[k][0];Tout[2*k+1]=p.m[k][0];}Tout[16]=p.v[0];}return ll[0];}
// constant-modulus equalizer (7 taps, normalized step, two passes), output of the last pass. asT=1: the update of Study T, whose imaginary part has the opposite sign of the gradient
void cma(const double*y,int n,double mu,int asT,double*out){const double c=asT?1:-1;const int L=7;double wr[7]={},wi[7]={};wr[3]=1;for(int r=0;r<2;r++)for(int i=0;i<n;i++){double sr[7],si[7],e=1e-6,a=0,b=0;for(int j=0;j<L;j++){int q=i+3-j;sr[j]=q>=0&&q<n?y[2*q]:0;si[j]=q>=0&&q<n?y[2*q+1]:0;e+=sr[j]*sr[j]+si[j]*si[j];a+=wr[j]*sr[j]+wi[j]*si[j];b+=wr[j]*si[j]-wi[j]*sr[j];}out[2*i]=a;out[2*i+1]=b;double g=mu/e*(a*a+b*b-1);double er=g*a,ei=g*b;for(int j=0;j<L;j++){wr[j]-=er*sr[j]+ei*si[j];wi[j]-=c*(ei*sr[j]-er*si[j]);}}}
// decision-directed trellis of Study T: differential decisions, then three rounds of least squares and Viterbi. x: information signs
void ddv(const double*yd,int n,double*x){std::vector<F>y(yd,yd+2*n),po(n);std::vector<unsigned char>bk;Par p;Sta st;double ll[W];std::vector<double>s(n);x[0]=1;for(int i=1;i<n;i++){double d=yd[2*i]*yd[2*i-2]+yd[2*i+1]*yd[2*i-1];x[i]=d>=0?1:-1;}
 for(int r=0;r<3;r++){s[0]=1;for(int i=1;i<n;i++)s[i]=s[i-1]*x[i];for(int k=0;k<8;k++)st.n[k][0]=st.r[k][0]=st.m[k][0]=0;double M[3][5]={};for(int i=0;i<n;i++){double v[3]={s[i],i>0?s[i-1]:0,i>1?s[i-2]:0};for(int a=0;a<3;a++){for(int b=0;b<3;b++)M[a][b]+=v[a]*v[b];M[a][3]+=v[a]*yd[2*i];M[a][4]+=v[a]*yd[2*i+1];}}
  for(int a=0;a<3;a++)for(int b=0;b<3;b++)if(b!=a){double f=M[b][a]/M[a][a];for(int c=a;c<5;c++)M[b][c]-=f*M[a][c];}for(int k=0;k<8;k++){double v[3]={sg(k&1),sg((k>>1)&1),sg(k>>2)};p.r[k][0]=p.m[k][0]=0;for(int a=0;a<3;a++){p.r[k][0]+=v[a]*M[a][3]/M[a][a];p.m[k][0]+=v[a]*M[a][4]/M[a][a];}}p.v[0]=1;
  hard(y.data(),n,p,0,st,ll,po.data(),bk);x[0]=1;for(int i=1;i<n;i++)x[i]=po[i]>.5?1:-1;}}
}
