/* Joint attempt of link.py (joint3) in integers. Samples Q12, block power 1; channel values Q16; noise floor n0 in Q20 of the block power. Tables BAS, PIN, SCI, A32, A168, EXPT from cost.py / joint_check.py. */
#ifndef NPI                                                                      /* known elements, all elements, elements of the short search; other values: ../redcap */
#define NPI 8
#define NEL 168
#define E1 32
#endif
typedef int32_t i32;typedef int64_t i64;
#ifdef STARTS                                                                    /* stored starts, table ZT (starts.py) */
#include "starts.h"
#define START(t) ATT=t;
#else
#define START(t)
#endif
static i32 HT[12][2],GT[12][2],E2[12][16],LL[2*(NEL-NPI)],RES;
static const int8_t SR[4]={1,1,-1,-1},SI[4]={1,-1,1,-1};
static uint32_t isq(uint32_t x){uint32_t r=0,b=1u<<30;while(b>x)b>>=2;while(b){if(x>=r+b){x-=r+b;r=(r>>1)+b;}else r>>=1;b>>=2;}return r;}
static void tables(const i32 th[6][2]){                                          /* channels / sqrt 2 on 12 subcarriers, Q12; E2: |u + v|^2 / 2 for the 16 pairs, Q16 */
 for(int c=0;c<12;c++){for(int f=0;f<2;f++){HT[c][f]=((i32)(((i64)BAS[c][0]*th[0][f]+(i64)BAS[c][1]*th[1][f]+(i64)BAS[c][2]*th[2][f])>>16)*181)>>8;GT[c][f]=((i32)(((i64)BAS[c][0]*th[3][f]+(i64)BAS[c][1]*th[4][f]+(i64)BAS[c][2]*th[5][f])>>16)*181)>>8;}
  for(int i=0;i<4;i++)for(int j=0;j<4;j++){i32 r=SR[i]*HT[c][0]-SI[i]*HT[c][1]+SR[j]*GT[c][0]-SI[j]*GT[c][1],q=SR[i]*HT[c][1]+SI[i]*HT[c][0]+SR[j]*GT[c][1]+SI[j]*GT[c][0];E2[c][4*i+j]=(i32)(((uint32_t)(r*r)+(uint32_t)(q*q))>>9);}}}
static inline i32 dist(const int16_t*y,int c,i32*d){                            /* (|y - u - v|^2 - |y|^2) / 2, Q16; returns the minimum */
 i32 a=(y[0]*HT[c][0]+y[1]*HT[c][1])>>8,b=(y[1]*HT[c][0]-y[0]*HT[c][1])>>8,p=(y[0]*GT[c][0]+y[1]*GT[c][1])>>8,q=(y[1]*GT[c][0]-y[0]*GT[c][1])>>8,A[4]={a+b,a-b,b-a,-a-b},B[4]={p+q,p-q,q-p,-p-q},m=0x7FFFFFFF;const i32*e=E2[c];
 for(int i=0;i<4;i++){i32 s=A[i];for(int j=0;j<4;j++){i32 v=*e++-s-B[j];*d++=v;if(v<m)m=v;}}return m;}
static i32 score(const int16_t(*y)[2],const uint8_t*k){i32 s=0,d[16];for(int n=0;n<E1;n++){i32 m=dist(y[n],SCI[n],d);if(n<NPI){const i32*p=d+4*k[n];m=p[0];for(int j=1;j<4;j++)if(p[j]<m)m=p[j];}s+=m>>4;}return s;}
#define MU(a,b) (((i64)(a)*(b))>>24)
static void solve(i64 M[6][6][2],i64 r[6][2],i32 th[6][2]){                      /* Hermitian, Q24, elimination without pivoting */
 for(int p=0;p<6;p++){i64 iv=((i64)1<<48)/(M[p][p][0]>16?M[p][p][0]:16);
  for(int i=p+1;i<6;i++){i64 a=MU(M[i][p][0],iv),b=MU(M[i][p][1],iv);for(int j=p+1;j<6;j++){M[i][j][0]-=MU(a,M[p][j][0])-MU(b,M[p][j][1]);M[i][j][1]-=MU(a,M[p][j][1])+MU(b,M[p][j][0]);}r[i][0]-=MU(a,r[p][0])-MU(b,r[p][1]);r[i][1]-=MU(a,r[p][1])+MU(b,r[p][0]);}M[p][p][1]=iv;}
 i64 t[6][2];for(int p=5;p>=0;p--){i64 a=r[p][0],b=r[p][1];for(int j=p+1;j<6;j++){a-=MU(M[p][j][0],t[j][0])-MU(M[p][j][1],t[j][1]);b-=MU(M[p][j][0],t[j][1])+MU(M[p][j][1],t[j][0]);}t[p][0]=MU(a,M[p][p][1]);t[p][1]=MU(b,M[p][p][1]);
  for(int f=0;f<2;f++){i64 v=t[p][f]>>8;th[p][f]=v>262143?262143:v<-262143?-262143:v;}}}
static void emstep(const int16_t(*y)[2],const uint8_t*k,i32 th[6][2],i32 v,i32 n0,int e){   /* v, n0 Q20 */
 i32 C[12][2]={{0}},R1[12][2]={{0}},R2[12][2]={{0}},d[16];tables(th);i32 iv=(1<<21)/(v>0?v:1);if(iv>8000)iv=8000;if(iv<1)iv=1;i32 lim=(8<<16)/iv;    /* iv: 2/v; weights below exp(-8) are dropped; (d - min) here is half the distance */
 for(int n=0;n<e;n++){int c=SCI[n],lo=0,hi=16;i32 m=dist(y[n],c,d);if(n<NPI){lo=4*k[n];hi=lo+4;m=d[lo];for(int j=lo+1;j<hi;j++)if(d[j]<m)m=d[j];}
  i32 wi[4]={0},wj[4]={0},W=0,cr=0,ci=0;for(int q=lo;q<hi;q++){i32 t=d[q]-m;if(t>=lim)continue;i32 w=EXPT[(t*iv)>>12];int i=q>>2,j=q&3;wi[i]+=w;wj[j]+=w;W+=w;switch(CM[q]){case 0:cr+=w;break;case 1:ci+=w;break;case 2:cr-=w;break;default:ci-=w;}}
  i32 g=(1<<24)/W,a=((wi[0]+wi[1]-wi[2]-wi[3])*g)>>12,b=((wi[0]-wi[1]+wi[2]-wi[3])*g)>>12,p=((wj[0]+wj[1]-wj[2]-wj[3])*g)>>12,q=((wj[0]-wj[1]+wj[2]-wj[3])*g)>>12;C[c][0]+=(cr*g)>>12;C[c][1]+=(ci*g)>>12;int y0=y[n][0],y1=y[n][1];
  R1[c][0]+=(a*y0+b*y1)>>6;R1[c][1]+=(a*y1-b*y0)>>6;R2[c][0]+=(p*y0+q*y1)>>6;R2[c][1]+=(p*y1-q*y0)>>6;}
 i64 M[6][6][2],r[6][2];const i32(*A)[3]=e==E1?A32:A168;i32 rc=(1<<24)/e;                                                                         /* everything divided by e, Q24 */
 for(int i=0;i<3;i++){for(int j=0;j<3;j++){i64 s=0,u=0;for(int c=0;c<12;c++){i32 b=BB[c][i][j];s+=(i64)b*C[c][0];u+=(i64)b*C[c][1];}s=(s>>12)*rc>>12;u=(u>>12)*rc>>12;M[i][j+3][0]=s;M[i][j+3][1]=u;M[j+3][i][0]=s;M[j+3][i][1]=-u;M[i][j][0]=M[i+3][j+3][0]=A[i][j];M[i][j][1]=M[i+3][j+3][1]=0;}
  i64 l=(((i64)n0*LAMQ[i])>>4)*rc>>20;l+=(1678*(i64)rc)>>24;M[i][i][0]+=l;M[i+3][i+3][0]+=l;
  for(int f=0;f<2;f++){i64 s=0,u=0;for(int c=0;c<12;c++){s+=(i64)BAS[c][i]*R1[c][f];u+=(i64)BAS[c][i]*R2[c][f];}r[i][f]=((s>>12)*rc>>18)*181>>8;r[i+3][f]=((u>>12)*rc>>18)*181>>8;}}
 solve(M,r,th);}
/* RN: random numbers of the starts, Q12 normal/sqrt 2, 4 x 2 */
void joint_attempt(const int16_t(*y)[2],const uint8_t*k,i32 n0,const int16_t(*rn)[2]){
 i32 h[3][2],bt[6][2],bs=0x7FFFFFFF;{i32 r[NPI][2];for(int i=0;i<NPI;i++){int a=y[i][0],b=y[i][1],s0=k[i]<2,s1=!(k[i]&1),p=s0?a:-a,q=s0?b:-b,u=s1?b:-b,v=s1?-a:a;r[i][0]=p+u;r[i][1]=q+v;}for(int j=0;j<3;j++)for(int f=0;f<2;f++){i32 s=0;for(int i=0;i<NPI;i++)s+=PIN[j][i]*r[i][f];h[j][f]=s>>8;}}
#ifdef H_INIT                                                                    /* repetitions (rep.h): first channel estimate over several groups of copies */
 if(H_INIT)for(int j=0;j<3;j++)for(int f=0;f<2;f++)h[j][f]=H_INIT[j][f];
#endif
 i32 one=1<<16,n6=n0>>4,x0=h[0][0]>>4,x1=h[0][1]>>4,p0=one-((x0*x0+x1*x1)>>8)-n6;if(p0<1311)p0=1311;i32 s0=isq((uint32_t)p0<<8)>>0;           /* Q12 */
 for(int p=0;p<4;p++){i32 th[6][2];int a=x0,b=x1;if(p>=2){a+=((s0*rn[p][0])>>12)*430>>10;b+=((s0*rn[p][1])>>12)*430>>10;}
  i32 q=(a*a+b*b)>>8,w=one-q-n6;if(w<1311)w=1311;i32 am=isq((uint32_t)w<<8),mg=isq((uint32_t)(a*a+b*b));if(mg<1)mg=1;i32 c=a*4096/mg,s=b*4096/mg,gr=(c*PH[p][0]-s*PH[p][1])>>12,gi=(c*PH[p][1]+s*PH[p][0])>>12;
  th[0][0]=a<<4;th[0][1]=b<<4;th[3][0]=am*gr>>8;th[3][1]=am*gi>>8;for(int j=1;j<3;j++)for(int f=0;f<2;f++){th[j][f]=h[j][f]>>1;th[j+3][f]=0;}
#ifdef W_INIT                                                                    /* memory of an earlier block (mem.h): other starts */
  if(W_INIT)warm_start(p,th);
#endif
  i32 v=4*n0+104858;for(int i=0;i<4;i++){emstep(y,k,th,v,n0,E1);v/=3;if(v<n0)v=n0;}
  tables(th);i32 e=score(y,k);if(e<bs){bs=e;for(int i=0;i<6;i++)for(int f=0;f<2;f++)bt[i][f]=th[i][f];}}
 for(int i=0;i<2;i++)emstep(y,k,bt,n0,n0,NEL);
#ifdef W_INIT
 for(int i=0;i<6;i++)for(int f=0;f<2;f++)BT[i][f]=bt[i][f];
#endif
 RES=0;tables(bt);for(int n=NPI;n<NEL;n++){i32 d[16],m[4];dist(y[n],SCI[n],d);for(int i=0;i<4;i++){i32*p=d+4*i,z=p[0];for(int j=1;j<4;j++)if(p[j]<z)z=p[j];m[i]=z;}i32 a=m[2]<m[3]?m[2]:m[3],b=m[0]<m[1]?m[0]:m[1];LL[2*(n-NPI)]=a-b;a=m[1]<m[3]?m[1]:m[3];b=m[0]<m[2]?m[0]:m[2];LL[2*(n-NPI)+1]=a-b;RES+=a<b?a:b;}}

