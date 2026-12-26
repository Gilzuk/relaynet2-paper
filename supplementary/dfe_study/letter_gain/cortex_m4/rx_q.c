/* The receivers of rx.c in fixed point: 16-bit data and weights, 32-bit sums, 64-bit products in the least-squares step only. No floating point. */
#include <stdint.h>
#include <string.h>
#include "data_q.h"
#define T 82
#define K 13
/* ---------- network. z, hidden values and gates Q12, weights Q(WB), sums Q(12+WB) ---------- */
#define H 10
static inline int32_t th(int32_t x){int32_t a=x<0?-x:x;if(a>=8<<12)return x<0?-4096:4096;int i=a>>7;int32_t y=tab[i]+(((a&127)*(tab[i+1]-tab[i])+64)>>7);return x<0?-y:y;}   /* Q12 -> Q12, table of 257 values */
static inline int32_t sg(int32_t x){return 2048+((th(x>>1)+1)>>1);}
static void gru(int d,const int16_t*z,const int16_t*s,int32_t*l){
 int32_t h[H]={0},r[H],u[H],n[H];const int16_t(*W)[3]=Wih[d];const int16_t(*U)[H]=Whh[d];
 for(int k=0;k<T;k++){int t=d?T-1-k:k;int32_t a=z[2*t],b=z[2*t+1],c=t<K?s[t]*4096:0;
  for(int j=0;j<3*H;j++){const int16_t*w=U[j];int32_t q=w[0]*h[0]+w[1]*h[1]+w[2]*h[2]+w[3]*h[3]+w[4]*h[4]+w[5]*h[5]+w[6]*h[6]+w[7]*h[7]+w[8]*h[8]+w[9]*h[9]+bh[d][j];
   int32_t p=W[j][0]*a+W[j][1]*b+W[j][2]*c+bi[d][j];if(j<H)r[j]=sg((p+q)>>WB);else if(j<2*H)u[j-H]=sg((p+q)>>WB);else n[j-2*H]=th((p>>WB)+((r[j-2*H]*(q>>WB))>>12));}
  int32_t o=0;for(int j=0;j<H;j++){h[j]=n[j]+((u[j]*(h[j]-n[j])+2048)>>12);o+=wo[d*H+j]*h[j];}l[t]+=o;}}
void network(const int16_t*z,const int16_t*s,int16_t*t){int32_t l[T];for(int i=0;i<T;i++)l[i]=bo;gru(0,z,s,l);gru(1,z,s,l);for(int i=0;i<T;i++)t[i]=i<K?s[i]:l[i]>=0?1:-1;}
/* ---------- joint trellis. Samples and branch values Q10, metrics Q20 >> 2 ---------- */
typedef struct{int32_t w[8][2],q[3][2];int64_t score;}par;                    /* cell values and interferer taps Q20 */
static unsigned char bp[T][16];static unsigned char ds[T],in[T];
static inline uint32_t sq(int32_t r,int32_t t){return (uint32_t)(r*r+t*t)>>2;}
#ifdef TABLE
/* The same trellis with |z-m|^2 - |z|^2 = |m|^2 - 2 z.u - 2 z.v for m = u + v: 22 multiplications per sample instead of 128, the rest are additions */
static void detect(int n,const int16_t*z,const int16_t*s,const par*p){
 int32_t u[8][2],v[8][2],E[4][4][4],c[16]={0},d[16];int end=0;
 for(int a=0;a<8;a++)for(int f=0;f<2;f++){u[a][f]=(p->w[a][f]+512)>>10;v[a][f]=(((a&1)?p->q[0][f]:-p->q[0][f])+((a&2)?p->q[1][f]:-p->q[1][f])+((a&4)?p->q[2][f]:-p->q[2][f])+512)>>10;
  u[a][f]=u[a][f]>12287?12287:u[a][f]<-12287?-12287:u[a][f];v[a][f]=v[a][f]>8191?8191:v[a][f]<-8191?-8191:v[a][f];}
 for(int b=0;b<4;b++)for(int a=0;a<4;a++)for(int m=0;m<4;m++){int x=a+4*(m>>1),y=b+4*(m&1);int32_t r=u[x][0]+v[y][0],i=u[x][1]+v[y][1];E[b][a][m]=(r*r+i*i)>>2;}
 for(int k=0;k<n;k++){int32_t z0=z[2*k]>>2,z1=z[2*k+1]>>2,A[8],B[8],g[2][8],lo=0x7FFFFFFF;int st=0,sp=1;if(k<K){st=s[k]>0;sp=2;}
  for(int x=0;x<8;x++){A[x]=-((z0*u[x][0]+z1*u[x][1])>>1);}
  int32_t q0=(z0*(v[1][0]-v[0][0])+z1*(v[1][1]-v[0][1]))>>1,q1=(z0*(v[2][0]-v[0][0])+z1*(v[2][1]-v[0][1]))>>1,q2=(z0*(v[4][0]-v[0][0])+z1*(v[4][1]-v[0][1]))>>1,o=0;
  B[0]=o;B[1]=o-q0;B[2]=o-q1;B[3]=B[1]-q1;for(int y=0;y<4;y++)B[y+4]=B[y]-q2;
  for(int h=0;h<2;h++){const int32_t*c0=c+4*h,*c1=c+4*h+8;                      /* previous interferer state h or h + 2 */
   for(int a=st;a<4;a+=sp){g[0][a]=c0[a>>1]+A[a];g[0][a+4]=c0[(a>>1)+2]+A[a+4];g[1][a]=c1[a>>1]+A[a];g[1][a+4]=c1[(a>>1)+2]+A[a+4];}
   for(int b=2*h;b<2*h+2;b++){int32_t b0=B[b],b1=B[b+4];
    for(int a=st;a<4;a+=sp){const int32_t*e=E[b][a];int32_t w=g[0][a]+e[0]+b0,C=g[1][a]+e[1]+b1;int q=(a>>1)+4*h;if(C<w){w=C;q+=8;}
     int32_t w2=g[0][a+4]+e[2]+b0;C=g[1][a+4]+e[3]+b1;int q2_=(a>>1)+2+4*h;if(C<w2){w2=C;q2_+=8;}if(w2<w){w=w2;q=q2_;}
     int ns=a+4*b;d[ns]=w;bp[k][ns]=q;if(w<lo){lo=w;end=ns;}}}}
  if(sp==2)for(int i=1-st;i<16;i+=2)d[i]=lo+(1<<28);
  for(int i=0;i<16;i++){int32_t r=d[i]-lo;c[i]=r>(1<<28)?1<<28:r;}}
 for(int k=n-1;k>=0;k--){ds[k]=end&1;in[k]=(end>>2)&1;end=bp[k][end];}}
#else
static void detect(int n,const int16_t*z,const int16_t*s,const par*p){
 static int32_t mu[16][4][2];static unsigned char pr[16][4];uint32_t c[16]={0},d[16];int32_t qv[8][2];int end=0;
 for(int a=0;a<8;a++)for(int f=0;f<2;f++)qv[a][f]=((a&1)?p->q[0][f]:-p->q[0][f])+((a&2)?p->q[1][f]:-p->q[1][f])+((a&4)?p->q[2][f]:-p->q[2][f]);
 for(int ns=0;ns<16;ns++)for(int m=0;m<4;m++){int a=ns&3,b=ns>>2,pa=(a>>1)|((m>>1)<<1),pb=(b>>1)|((m&1)<<1),x=(pa<<1)|(a&1),y=(pb<<1)|(b&1);pr[ns][m]=pa|(pb<<2);
  for(int f=0;f<2;f++){int32_t v=(p->w[x][f]+qv[y][f]+512)>>10;mu[ns][m][f]=v>16383?16383:v<-16383?-16383:v;}}
 for(int k=0;k<n;k++){uint32_t lo=0xFFFFFFFF;int32_t z0=z[2*k]>>2,z1=z[2*k+1]>>2;int kn=k<K?(s[k]>0):-1;
  for(int ns=0;ns<16;ns++){if(kn>=0&&kn!=(ns&1)){d[ns]=1u<<30;continue;}
   const int32_t*u=mu[ns][0];const unsigned char*q=pr[ns];uint32_t b=c[q[0]]+sq(z0-u[0],z1-u[1]);int e=q[0];
   uint32_t C=c[q[1]]+sq(z0-u[2],z1-u[3]);if(C<b){b=C;e=q[1];}
   C=c[q[2]]+sq(z0-u[4],z1-u[5]);if(C<b){b=C;e=q[2];}
   C=c[q[3]]+sq(z0-u[6],z1-u[7]);if(C<b){b=C;e=q[3];}
   d[ns]=b;bp[k][ns]=e;if(b<lo){lo=b;end=ns;}}
  for(int i=0;i<16;i++){uint32_t v=d[i]-lo;c[i]=v>(1u<<30)?1u<<30:v;}}
 for(int k=n-1;k>=0;k--){ds[k]=end&1;in[k]=(end>>2)&1;end=bp[k][end];}}
#endif
#define M(a,b) ((int32_t)(((int64_t)(a)*(b))>>20))
static inline int32_t dv(int32_t a,int32_t b){int64_t q=((int64_t)a<<20)/b;return q>1<<30?1<<30:q<-(1<<30)?-(1<<30):(int32_t)q;}
static void fit(int n,const int16_t*z,par*p,int score){                        /* Q20; the 8 cells are eliminated, 3 x 3 remains */
 int cnt[8]={0},m[8][3]={{0}},g[3][3]={{0}};int32_t y[8][2]={{0}},v[3][2]={{0}},A[3][3];int64_t e=0;
 for(int k=2;k<n;k++){int c=ds[k]|(ds[k-1]<<1)|(ds[k-2]<<2),i[3]={2*in[k]-1,2*in[k-1]-1,2*in[k-2]-1};int32_t a=z[2*k],b=z[2*k+1];
  cnt[c]++;y[c][0]+=a;y[c][1]+=b;if(score)e+=a*a+b*b;for(int j=0;j<3;j++){m[c][j]+=i[j];if(i[j]>0){v[j][0]+=a;v[j][1]+=b;}else{v[j][0]-=a;v[j][1]-=b;}}g[0][1]+=i[0]*i[1];g[0][2]+=i[0]*i[2];g[1][2]+=i[1]*i[2];}
 e<<=16;                                                                        /* Q24 -> Q40 */
 for(int j=0;j<3;j++)for(int f=0;f<2;f++)v[j][f]*=256;int32_t vv[3][2];memcpy(vv,v,sizeof v);
 for(int j=0;j<3;j++)for(int l=j;l<3;l++)A[j][l]=l==j?(n-2)*(1<<20)+10486:g[j][l]*(1<<20);
 int32_t yr[8][2];
 for(int c=0;c<8;c++){int32_t di=inv[cnt[c]];for(int f=0;f<2;f++)yr[c][f]=y[c][f]*256+LAMQ*W0[c][f];if(!cnt[c])continue;
  for(int j=0;j<3;j++){int32_t h=m[c][j]*di;for(int l=j;l<3;l++)A[j][l]-=h*m[c][l];v[j][0]-=M(h,yr[c][0]);v[j][1]-=M(h,yr[c][1]);}}
 int32_t l1=dv(A[0][1],A[0][0]),l2=dv(A[0][2],A[0][0]);A[1][1]-=M(l1,A[0][1]);A[1][2]-=M(l1,A[0][2]);A[2][2]-=M(l2,A[0][2]);if(A[1][1]<1024)A[1][1]=1024;int32_t l3=dv(A[1][2],A[1][1]);A[2][2]-=M(l3,A[1][2]);if(A[2][2]<1024)A[2][2]=1024;
 for(int f=0;f<2;f++){v[1][f]-=M(l1,v[0][f]);v[2][f]-=M(l2,v[0][f]);v[2][f]-=M(l3,v[1][f]);p->q[2][f]=dv(v[2][f],A[2][2]);p->q[1][f]=dv(v[1][f]-M(A[1][2],p->q[2][f]),A[1][1]);p->q[0][f]=dv(v[0][f]-M(A[0][1],p->q[1][f])-M(A[0][2],p->q[2][f]),A[0][0]);}
 for(int c=0;c<8;c++)for(int f=0;f<2;f++)p->w[c][f]=M(yr[c][f]-m[c][0]*p->q[0][f]-m[c][1]*p->q[1][f]-m[c][2]*p->q[2][f],inv[cnt[c]]);
 if(score){for(int f=0;f<2;f++){for(int c=0;c<8;c++)e+=(int64_t)LAMQ*W0[c][f]*W0[c][f]-(int64_t)p->w[c][f]*yr[c][f];for(int j=0;j<3;j++)e-=(int64_t)p->q[j][f]*(vv[j][f]+M(10486,p->q[j][f]));}p->score=e;}}
static void em(int n,const int16_t*z,const int16_t*s,par*p,int it){for(int i=0;i<it;i++){detect(n,z,s,p);fit(n,z,p,i==it-1);}}
static uint32_t isqrt(uint32_t x){uint32_t r=0,b=1u<<30;while(b>x)b>>=2;while(b){if(x>=r+b){x-=r+b;r=(r>>1)+b;}else r>>=1;b>>=2;}return r;}
void search(const int16_t*z,const int16_t*s,const int16_t*st,int P,int K1,int S,int R,int16_t*t){
 static par a[24];int o[24];uint32_t e=0;for(int k=0;k<T;k++)e+=(uint32_t)(z[2*k+1]*z[2*k+1])>>4;e=isqrt(e/T)*4*2;                        /* Q12 */
 for(int i=0;i<P;i++){memcpy(a[i].w,W0,sizeof W0);for(int j=0;j<6;j++)a[i].q[j/2][j&1]=(st[6*i+j]*(int32_t)e)>>7;em(K,z,s,&a[i],K1);int j=i;for(;j>0&&a[o[j-1]].score>a[i].score;j--)o[j]=o[j-1];o[j]=i;}
 int b=o[0];for(int i=0;i<S;i++){em(T,z,s,&a[o[i]],R);if(!i||a[o[i]].score<a[b].score)b=o[i];}
 detect(T,z,s,&a[b]);for(int k=0;k<T;k++)t[k]=ds[k]?1:-1;}
int errors(const int16_t*t,const int16_t*s){int e=0;for(int k=K;k<K+64;k++)e+=(t[k]*t[k-1]!=s[k]*s[k-1]);return e;}
