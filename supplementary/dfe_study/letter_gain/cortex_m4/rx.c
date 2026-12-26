/* Network receiver and joint trellis search for a Cortex-M4F (single precision). data.h is written by run.py. */
#include <math.h>
#include <string.h>
#include "data.h"
#define T 82
#define K 13
/* ---------- network: bidirectional GRU, 10 units per direction ---------- */
#define H 10
#define TN 256
static float tab[TN+2];                                   /* tanh on [0,8], linear interpolation */
void init_table(void){for(int i=0;i<TN+2;i++)tab[i]=tanhf(i*8.f/TN);}
static inline float th(float x){float a=fabsf(x)*(TN/8.f);if(a>=TN)return x<0?-1.f:1.f;int i=(int)a;float y=tab[i]+(a-i)*(tab[i+1]-tab[i]);return x<0?-y:y;}
static inline float sg(float x){return .5f+.5f*th(.5f*x);}
static void gru(int d,const float*z,const float*s,float*l){
 float h[H]={0},r[H],u[H],n[H];const float(*W)[3]=Wih[d];const float(*U)[H]=Whh[d];
 for(int k=0;k<T;k++){int t=d?T-1-k:k;float a=z[2*t],b=z[2*t+1],c=t<K?s[t]:0.f;
  for(int j=0;j<3*H;j++){const float*w=U[j];float q=w[0]*h[0]+w[1]*h[1]+w[2]*h[2]+w[3]*h[3]+w[4]*h[4]+w[5]*h[5]+w[6]*h[6]+w[7]*h[7]+w[8]*h[8]+w[9]*h[9]+bh[d][j];
   float p=W[j][0]*a+W[j][1]*b+W[j][2]*c+bi[d][j];if(j<H)r[j]=sg(p+q);else if(j<2*H)u[j-H]=sg(p+q);else n[j-2*H]=th(p+r[j-2*H]*q);}
  float o=0;for(int j=0;j<H;j++){h[j]=n[j]+u[j]*(h[j]-n[j]);o+=wo[d*H+j]*h[j];}l[t]+=o;}}
void network(const float*z,const float*s,float*t){float l[T];for(int i=0;i<T;i++)l[i]=bo;gru(0,z,s,l);gru(1,z,s,l);for(int i=0;i<T;i++)t[i]=i<K?s[i]:l[i]>=0?1.f:-1.f;}
/* ---------- joint trellis: 16 states, 64 branches ---------- */
typedef struct{float w[8][2],q[3][2],score;}par;
static unsigned char bp[T][16];static unsigned char ds[T],in[T];
static void detect(int n,const float*z,const float*s,const par*p){          /* s: known symbols for the first K */
 static float mu[16][4][2];static unsigned char pr[16][4];float c[16]={0},d[16],qv[8][2];int end=0;
 for(int a=0;a<8;a++)for(int f=0;f<2;f++)qv[a][f]=((a&1)?p->q[0][f]:-p->q[0][f])+((a&2)?p->q[1][f]:-p->q[1][f])+((a&4)?p->q[2][f]:-p->q[2][f]);
 for(int ns=0;ns<16;ns++)for(int m=0;m<4;m++){int a=ns&3,b=ns>>2,pa=(a>>1)|((m>>1)<<1),pb=(b>>1)|((m&1)<<1),x=(pa<<1)|(a&1),y=(pb<<1)|(b&1);pr[ns][m]=pa|(pb<<2);for(int f=0;f<2;f++)mu[ns][m][f]=p->w[x][f]+qv[y][f];}
 for(int k=0;k<n;k++){float lo=1e18f,z0=z[2*k],z1=z[2*k+1];int kn=k<K?(s[k]>0):-1;
  for(int ns=0;ns<16;ns++){if(kn>=0&&kn!=(ns&1)){d[ns]=1e17f;continue;}
   const float*u=mu[ns][0];const unsigned char*q=pr[ns];float r=z0-u[0],t=z1-u[1],b=c[q[0]]+r*r+t*t;int e=q[0];
   r=z0-u[2];t=z1-u[3];float C=c[q[1]]+r*r+t*t;if(C<b){b=C;e=q[1];}
   r=z0-u[4];t=z1-u[5];C=c[q[2]]+r*r+t*t;if(C<b){b=C;e=q[2];}
   r=z0-u[6];t=z1-u[7];C=c[q[3]]+r*r+t*t;if(C<b){b=C;e=q[3];}
   d[ns]=b;bp[k][ns]=e;if(b<lo){lo=b;end=ns;}}
  for(int i=0;i<16;i++)c[i]=d[i]-lo;}
 for(int k=n-1;k>=0;k--){ds[k]=end&1;in[k]=(end>>2)&1;end=bp[k][end];}}
static void fit(int n,const float*z,par*p,int score){                        /* least squares; the 8 cells are eliminated, 3 x 3 remains */
 int cnt[8]={0},m[8][3]={{0}},g[3][3]={{0}};float y[8][2]={{0}},v[3][2]={{0}},A[3][3],e=0;
 for(int k=2;k<n;k++){int c=ds[k]|(ds[k-1]<<1)|(ds[k-2]<<2),i[3]={2*in[k]-1,2*in[k-1]-1,2*in[k-2]-1};float a=z[2*k],b=z[2*k+1];
  cnt[c]++;y[c][0]+=a;y[c][1]+=b;if(score)e+=a*a+b*b;for(int j=0;j<3;j++){m[c][j]+=i[j];if(i[j]>0){v[j][0]+=a;v[j][1]+=b;}else{v[j][0]-=a;v[j][1]-=b;}}g[0][1]+=i[0]*i[1];g[0][2]+=i[0]*i[2];g[1][2]+=i[1]*i[2];}
 float vv[3][2];memcpy(vv,v,sizeof v);
 for(int j=0;j<3;j++)for(int l=j;l<3;l++)A[j][l]=l==j?n-2+.01f:g[j][l];
 float yr[8][2],di[8];
 for(int c=0;c<8;c++){di[c]=1.f/(cnt[c]+LAM);for(int f=0;f<2;f++)yr[c][f]=y[c][f]+LAM*W0[c][f];if(!cnt[c])continue;
  for(int j=0;j<3;j++){float h=m[c][j]*di[c];for(int l=j;l<3;l++)A[j][l]-=h*m[c][l];v[j][0]-=h*yr[c][0];v[j][1]-=h*yr[c][1];}}
 float l1=A[0][1]/A[0][0],l2=A[0][2]/A[0][0];A[1][1]-=l1*A[0][1];A[1][2]-=l1*A[0][2];A[2][2]-=l2*A[0][2];float l3=A[1][2]/A[1][1];A[2][2]-=l3*A[1][2];
 for(int f=0;f<2;f++){v[1][f]-=l1*v[0][f];v[2][f]-=l2*v[0][f];v[2][f]-=l3*v[1][f];p->q[2][f]=v[2][f]/A[2][2];p->q[1][f]=(v[1][f]-A[1][2]*p->q[2][f])/A[1][1];p->q[0][f]=(v[0][f]-A[0][1]*p->q[1][f]-A[0][2]*p->q[2][f])/A[0][0];}
 for(int c=0;c<8;c++)for(int f=0;f<2;f++)p->w[c][f]=(yr[c][f]-m[c][0]*p->q[0][f]-m[c][1]*p->q[1][f]-m[c][2]*p->q[2][f])*di[c];
 if(score){for(int f=0;f<2;f++){for(int c=0;c<8;c++)e+=LAM*W0[c][f]*W0[c][f]-p->w[c][f]*yr[c][f];for(int j=0;j<3;j++)e-=p->q[j][f]*(vv[j][f]+.01f*p->q[j][f]);}
  for(int f=0;f<2;f++)for(int j=0;j<3;j++)e+=0.f;p->score=e;}}
static void em(int n,const float*z,const float*s,par*p,int it){for(int i=0;i<it;i++){detect(n,z,s,p);fit(n,z,p,i==it-1);}}
void search(const float*z,const float*s,const float*st,int P,int K1,int S,int R,float*t){
 static par a[24];int o[24];float e=0;for(int k=0;k<T;k++)e+=z[2*k+1]*z[2*k+1];e=sqrtf(e/T)*2;
 for(int i=0;i<P;i++){memcpy(a[i].w,W0,sizeof W0);for(int j=0;j<6;j++)a[i].q[j/2][j&1]=st[6*i+j]*e;em(K,z,s,&a[i],K1);int j=i;for(;j>0&&a[o[j-1]].score>a[i].score;j--)o[j]=o[j-1];o[j]=i;}
 int b=o[0];for(int i=0;i<S;i++){em(T,z,s,&a[o[i]],R);if(!i||a[o[i]].score<a[b].score)b=o[i];}
 detect(T,z,s,&a[b]);for(int k=0;k<T;k++)t[k]=ds[k]?1.f:-1.f;}
int errors(const float*t,const float*s){int e=0;for(int k=K;k<K+64;k++)e+=(t[k]*t[k-1]!=s[k]*s[k-1]);return e;}
