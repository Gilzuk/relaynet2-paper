#include <stdint.h>
#include <stdlib.h>
#ifdef __CUDACC__
#define DEV __device__
#define TAB_ __constant__ const
#define __builtin_clz __clz
#else
#define DEV
#define TAB_ static const
#endif
#define YN 336
#define KN 8
#define NN 1
#define RN 32
#define CN 144
#define W_ 68
#define NPI 8
#define NEL 168
#define E1 32

typedef int32_t i32;typedef int64_t i64;
TAB_ int8_t SR[4]={1,1,-1,-1},SI[4]={1,-1,1,-1};
TAB_ int16_t PIN[3][8]={{265,389,318,477,265,389,318,477},{-529,140,-248,636,-529,140,-248,636},{165,-143,-121,99,165,-143,-121,99}};
TAB_ int16_t BAS[12][3]={{4096,-4096,3686},{4096,-3351,1655},{4096,-2607,30},{4096,-1862,-1188},{4096,-1117,-2001},{4096,-372,-2407},{4096,372,-2407},{4096,1117,-2001},{4096,1862,-1188},{4096,2607,30},{4096,3351,1655},{4096,4096,3686}};
TAB_ int16_t BB[12][3][3]={{{4096,-4096,3686},{-4096,4096,-3686},{3686,-3686,3318}},{{4096,-3351,1655},{-3351,2742,-1354},{1655,-1354,669}},{{4096,-2607,30},{-2607,1659,-19},{30,-19,0}},{{4096,-1862,-1188},{-1862,846,540},{-1188,540,345}},{{4096,-1117,-2001},{-1117,305,546},{-2001,546,977}},{{4096,-372,-2407},{-372,34,219},{-2407,219,1414}},{{4096,372,-2407},{372,34,-219},{-2407,-219,1414}},{{4096,1117,-2001},{1117,305,-546},{-2001,-546,977}},{{4096,1862,-1188},{1862,846,-540},{-1188,-540,345}},{{4096,2607,30},{2607,1659,19},{30,19,0}},{{4096,3351,1655},{3351,2742,1354},{1655,1354,669}},{{4096,4096,3686},{4096,4096,3686},{3686,3686,3318}}};
TAB_ uint8_t SCI[168]={0,6,3,9,0,6,3,9,10,11,5,10,5,3,6,8,8,9,6,3,7,4,5,11,1,2,10,10,0,10,0,5,7,3,4,2,5,6,5,2,8,1,1,4,3,1,1,6,8,6,1,11,2,5,6,11,3,0,1,2,4,2,11,8,5,8,2,0,2,0,7,8,9,10,3,7,7,1,7,1,8,4,1,0,10,7,8,1,9,4,5,4,8,11,7,10,5,5,11,3,6,10,3,3,6,8,11,0,1,9,4,2,6,6,9,7,5,0,7,9,9,6,2,2,11,0,1,0,3,4,9,6,4,9,2,3,9,1,10,4,7,2,0,8,8,10,10,2,4,10,4,11,7,0,8,7,7,11,11,9,11,5,10,4,11,5,9,3};
TAB_ int32_t A32[3][3]={{16777216,857926,228780},{857926,6863407,-107064},{228780,-107064,5024984}};
TAB_ int32_t A168[3][3]={{16777216,0,-152520},{0,6609201,0},{-152520,0,4589599}};
TAB_ int32_t LAMQ[3]={26,1280,5120};
TAB_ int16_t EXPT[130]={3970,3729,3503,3291,3092,2904,2729,2563,2408,2262,2125,1996,1875,1762,1655,1555,1460,1372,1289,1211,1137,1069,1004,943,886,832,782,734,690,648,609,572,537,505,474,445,418,393,369,347,326,306,288,270,254,238,224,210,198,186,174,164,154,145,136,128,120,113,106,99,93,88,82,77,73,68,64,60,57,53,50,47,44,41,39,37,34,32,30,28,27,25,24,22,21,20,18,17,16,15,14,13,13,12,11,10,10,9,9,8,8,7,7,6,6,6,5,5,5,4,4,4,4,3,3,3,3,3,2,2,2,2,2,2,2,2,2,1,1,1};
TAB_ int16_t PH[4][2]={{4023,768},{2302,3388},{3423,2249},{831,4011}};
TAB_ uint8_t CM[16]={0,3,1,2,1,0,2,3,3,2,0,1,2,1,3,0};
TAB_ uint16_t RMI[320]={17,49,81,113,1,33,65,97,129,25,57,89,121,9,41,73,105,137,21,53,85,117,5,37,69,101,133,29,61,93,125,13,45,77,109,141,19,51,83,115,3,35,67,99,131,27,59,91,123,11,43,75,107,139,23,55,87,119,7,39,71,103,135,31,63,95,127,15,47,79,111,143,16,48,80,112,0,32,64,96,128,24,56,88,120,8,40,72,104,136,20,52,84,116,4,36,68,100,132,28,60,92,124,12,44,76,108,140,18,50,82,114,2,34,66,98,130,26,58,90,122,10,42,74,106,138,22,54,86,118,6,38,70,102,134,30,62,94,126,14,46,78,110,142,161,193,225,257,145,177,209,241,273,169,201,233,265,153,185,217,249,281,165,197,229,261,149,181,213,245,277,173,205,237,269,157,189,221,253,285,163,195,227,259,147,179,211,243,275,171,203,235,267,155,187,219,251,283,167,199,231,263,151,183,215,247,279,175,207,239,271,159,191,223,255,287,160,192,224,256,144,176,208,240,272,168,200,232,264,152,184,216,248,280,164,196,228,260,148,180,212,244,276,172,204,236,268,156,188,220,252,284,162,194,226,258,146,178,210,242,274,170,202,234,266,154,186,218,250,282,166,198,230,262,150,182,214,246,278,174,206,238,270,158,190,222,254,286,305,337,369,401,289,321,353,385,417,313,345,377,409,297,329,361,393,425,309,341,373,405,293,325,357,389,421,317,349,381,413,301};
TAB_ uint8_t CB[32]={0,4,1,5,6,2,7,3,7,3,6,2,1,5,0,4,3,7,2,6,5,1,4,0,4,0,5,1,2,6,3,7};
struct S_{
/* Joint attempt of link.py (joint3) in integers. Samples Q12, block power 1; channel values Q16; noise floor n0 in Q20 of the block power. Tables BAS, PIN, SCI, A32, A168, EXPT from cost.py / joint_check.py. */
i32 HT[12][2],GT[12][2],E2[12][16],LL[2*(NEL-NPI)],RES;
DEV uint32_t isq(uint32_t x){uint32_t r=0,b=1u<<30;while(b>x)b>>=2;while(b){if(x>=r+b){x-=r+b;r=(r>>1)+b;}else r>>=1;b>>=2;}return r;}
DEV void tables(const i32 th[6][2]){                                          /* channels / sqrt 2 on 12 subcarriers, Q12; E2: |u + v|^2 / 2 for the 16 pairs, Q16 */
 for(int c=0;c<12;c++){for(int f=0;f<2;f++){HT[c][f]=((i32)(((i64)BAS[c][0]*th[0][f]+(i64)BAS[c][1]*th[1][f]+(i64)BAS[c][2]*th[2][f])>>16)*181)>>8;GT[c][f]=((i32)(((i64)BAS[c][0]*th[3][f]+(i64)BAS[c][1]*th[4][f]+(i64)BAS[c][2]*th[5][f])>>16)*181)>>8;}
  for(int i=0;i<4;i++)for(int j=0;j<4;j++){i32 r=SR[i]*HT[c][0]-SI[i]*HT[c][1]+SR[j]*GT[c][0]-SI[j]*GT[c][1],q=SR[i]*HT[c][1]+SI[i]*HT[c][0]+SR[j]*GT[c][1]+SI[j]*GT[c][0];E2[c][4*i+j]=(i32)(((uint32_t)(r*r)+(uint32_t)(q*q))>>9);}}}
DEV i32 dist(const int16_t*y,int c,i32*d){                            /* (|y - u - v|^2 - |y|^2) / 2, Q16; returns the minimum */
 i32 a=(y[0]*HT[c][0]+y[1]*HT[c][1])>>8,b=(y[1]*HT[c][0]-y[0]*HT[c][1])>>8,p=(y[0]*GT[c][0]+y[1]*GT[c][1])>>8,q=(y[1]*GT[c][0]-y[0]*GT[c][1])>>8,A[4]={a+b,a-b,b-a,-a-b},B[4]={p+q,p-q,q-p,-p-q},m=0x7FFFFFFF;const i32*e=E2[c];
 for(int i=0;i<4;i++){i32 s=A[i];for(int j=0;j<4;j++){i32 v=*e++-s-B[j];*d++=v;if(v<m)m=v;}}return m;}
DEV i32 score(const int16_t(*y)[2],const uint8_t*k){i32 s=0,d[16];for(int n=0;n<E1;n++){i32 m=dist(y[n],SCI[n],d);if(n<NPI){const i32*p=d+4*k[n];m=p[0];for(int j=1;j<4;j++)if(p[j]<m)m=p[j];}s+=m>>4;}return s;}
#define MU(a,b) (((i64)(a)*(b))>>24)
DEV void solve(i64 M[6][6][2],i64 r[6][2],i32 th[6][2]){                      /* Hermitian, Q24, elimination without pivoting */
 for(int p=0;p<6;p++){i64 iv=((i64)1<<48)/(M[p][p][0]>16?M[p][p][0]:16);
  for(int i=p+1;i<6;i++){i64 a=MU(M[i][p][0],iv),b=MU(M[i][p][1],iv);for(int j=p+1;j<6;j++){M[i][j][0]-=MU(a,M[p][j][0])-MU(b,M[p][j][1]);M[i][j][1]-=MU(a,M[p][j][1])+MU(b,M[p][j][0]);}r[i][0]-=MU(a,r[p][0])-MU(b,r[p][1]);r[i][1]-=MU(a,r[p][1])+MU(b,r[p][0]);}M[p][p][1]=iv;}
 i64 t[6][2];for(int p=5;p>=0;p--){i64 a=r[p][0],b=r[p][1];for(int j=p+1;j<6;j++){a-=MU(M[p][j][0],t[j][0])-MU(M[p][j][1],t[j][1]);b-=MU(M[p][j][0],t[j][1])+MU(M[p][j][1],t[j][0]);}t[p][0]=MU(a,M[p][p][1]);t[p][1]=MU(b,M[p][p][1]);
  for(int f=0;f<2;f++){i64 v=t[p][f]>>8;th[p][f]=v>262143?262143:v<-262143?-262143:v;}}}
DEV void emstep(const int16_t(*y)[2],const uint8_t*k,i32 th[6][2],i32 v,i32 n0,int e){   /* v, n0 Q20 */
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
DEV void joint_attempt(const int16_t(*y)[2],const uint8_t*k,i32 n0,const int16_t(*rn)[2]){
 i32 h[3][2],bt[6][2],bs=0x7FFFFFFF;{i32 r[NPI][2];for(int i=0;i<NPI;i++){int a=y[i][0],b=y[i][1],s0=k[i]<2,s1=!(k[i]&1),p=s0?a:-a,q=s0?b:-b,u=s1?b:-b,v=s1?-a:a;r[i][0]=p+u;r[i][1]=q+v;}for(int j=0;j<3;j++)for(int f=0;f<2;f++){i32 s=0;for(int i=0;i<NPI;i++)s+=PIN[j][i]*r[i][f];h[j][f]=s>>8;}}
#ifdef H_INIT                                                                    /* repetitions (rep.h): first channel estimate over several groups of copies */
 if(H_INIT)for(int j=0;j<3;j++)for(int f=0;f<2;f++)h[j][f]=H_INIT[j][f];
#endif
 i32 one=1<<16,n6=n0>>4,x0=h[0][0]>>4,x1=h[0][1]>>4,p0=one-((x0*x0+x1*x1)>>8)-n6;if(p0<1311)p0=1311;i32 s0=isq((uint32_t)p0<<8)>>0;           /* Q12 */
 for(int p=0;p<4;p++){i32 th[6][2];int a=x0,b=x1;if(p>=2){a+=((s0*rn[p][0])>>12)*430>>10;b+=((s0*rn[p][1])>>12)*430>>10;}
  i32 q=(a*a+b*b)>>8,w=one-q-n6;if(w<1311)w=1311;i32 am=isq((uint32_t)w<<8),mg=isq((uint32_t)(a*a+b*b));if(mg<1)mg=1;i32 c=a*4096/mg,s=b*4096/mg,gr=(c*PH[p][0]-s*PH[p][1])>>12,gi=(c*PH[p][1]+s*PH[p][0])>>12;
  th[0][0]=a<<4;th[0][1]=b<<4;th[3][0]=am*gr>>8;th[3][1]=am*gi>>8;for(int j=1;j<3;j++)for(int f=0;f<2;f++){th[j][f]=h[j][f]>>1;th[j+3][f]=0;}
  i32 v=4*n0+104858;for(int i=0;i<4;i++){emstep(y,k,th,v,n0,E1);v/=3;if(v<n0)v=n0;}
  tables(th);i32 e=score(y,k);if(e<bs){bs=e;for(int i=0;i<6;i++)for(int f=0;f<2;f++)bt[i][f]=th[i][f];}}
 for(int i=0;i<2;i++)emstep(y,k,bt,n0,n0,NEL);
 RES=0;tables(bt);for(int n=NPI;n<NEL;n++){i32 d[16],m[4];dist(y[n],SCI[n],d);for(int i=0;i<4;i++){i32*p=d+4*i,z=p[0];for(int j=1;j<4;j++)if(p[j]<z)z=p[j];m[i]=z;}i32 a=m[2]<m[3]?m[2]:m[3],b=m[0]<m[1]?m[0]:m[1];LL[2*(n-NPI)]=a-b;a=m[1]<m[3]?m[1]:m[3];b=m[0]<m[2]?m[0]:m[2];LL[2*(n-NPI)+1]=a-b;RES+=a<b?a:b;}}
/* The complete NB-IoT receiver in integers: simple stage, joint attempts (joint.h), tail-biting decoder in three rounds, selector (features, networks or linear rules, thresholds). Used by the simulation on this computer (rx.py) and by the chip (full.c), so both run the same code.
   Input: samples Q12 of a block scaled to power 1 (gain control), noise floor n0 Q20. */
#ifndef TICK
#define TICK(p)
#define TOCK(p)
#endif
i32 RP[8][2],zr[320],Mx[2][64];int16_t H12[12][2];int8_t xs[3][144];uint32_t dec[432][2],PW;uint8_t bits[144];
DEV i32 lg(uint32_t v){if(!v)v=1;int e=31-__builtin_clz(v);uint32_t f=e>8?v>>(e-8):v<<(8-e);return (e<<8)+(i32)(f-256);}   /* about 256 log2 v */
DEV i32 load(const i32*v,i32*mean){uint32_t s=0;for(int i=0;i<320;i++)s+=v[i]<0?-v[i]:v[i];i32 m=s/320+1,q=(12<<20)/m;for(int i=0;i<320;i++){i32 z=(v[i]>>2)*q>>18;((int8_t*)xs)[RMI[i]]=z>31?31:z<-31?-31:z;}*mean=m;return s;}   /* reliabilities to 6 bits */
DEV uint32_t simple(const int16_t(*y)[2],const uint8_t*k,i32*m){
 i32 h[3][2];for(int i=0;i<8;i++){int a=y[i][0],b=y[i][1],s0=k[i]<2,s1=!(k[i]&1),p=s0?a:-a,q=s0?b:-b,u=s1?b:-b,v=s1?-a:a;RP[i][0]=p+u;RP[i][1]=q+v;}
 for(int j=0;j<3;j++)for(int f=0;f<2;f++){i32 s=0;for(int i=0;i<8;i++)s+=PIN[j][i]*RP[i][f];h[j][f]=s>>12;}
 for(int c=0;c<12;c++)for(int f=0;f<2;f++){i32 v=(BAS[c][0]*h[0][f]+BAS[c][1]*h[1][f]+BAS[c][2]*h[2][f])>>12;H12[c][f]=v>20000?20000:v<-20000?-20000:v;}
 for(int i=0;i<160;i++){int a=y[i+8][0],b=y[i+8][1];const int16_t*g=H12[SCI[i+8]];zr[2*i]=(a*g[0]>>8)+(b*g[1]>>8);zr[2*i+1]=(b*g[0]>>8)-(a*g[1]>>8);}
 return load(zr,m);}
DEV void feat1(const int16_t(*y)[2],uint32_t S,i32 m,i32 n0,i32*f){                               /* before anything is decoded */
 uint32_t p=0,q=0,h=0,w=0,s=0,r=0;for(int i=0;i<160;i++){int a=y[i+8][0],b=y[i+8][1];uint32_t e=(uint32_t)(a*a+b*b)>>8;p+=e;e>>=8;q+=e*e;const int16_t*g=H12[SCI[i+8]];h+=(uint32_t)(g[0]*g[0]+g[1]*g[1])>>8;}
 for(int i=0;i<320;i++){i32 a=zr[i]<0?-zr[i]:zr[i],d=(a-m)>>6;s+=(uint32_t)(d*d)>>4;w+=a<m>>2;}
 for(int i=0;i<8;i++){const int16_t*g=H12[SCI[i]];int a=RP[i][0]-(g[0]*181>>7),b=RP[i][1]-(g[1]*181>>7);a>>=3;b>>=3;r+=(uint32_t)(a*a+b*b)>>2;}
 PW=p;i32 dd=(i32)(p+h)-(i32)((S>>7)*181);f[0]=lg(h);f[1]=lg(r);f[2]=lg(n0);f[3]=lg(dd>1?dd:1);f[4]=lg(m);f[5]=lg(s);f[6]=lg(q);f[7]=w<<2;}
DEV void feat2(i32 m,i32*f){                                                                     /* after a joint attempt, before its decoding: fit, both powers, angle between the cells modulo 90 degrees, reliabilities */
 uint32_t h=0,g=0,w=0;i32 a=0,b=0;for(int c=0;c<12;c++){h+=(uint32_t)(HT[c][0]*HT[c][0]+HT[c][1]*HT[c][1])>>6;g+=(uint32_t)(GT[c][0]*GT[c][0]+GT[c][1]*GT[c][1])>>6;a+=(HT[c][0]*GT[c][0]+HT[c][1]*GT[c][1])>>8;b+=(HT[c][0]*GT[c][1]-HT[c][1]*GT[c][0])>>8;}
 for(int i=0;i<320;i++){i32 v=LL[i]<0?-LL[i]:LL[i];w+=v<m>>2;}a=a<0?-a:a;b=b<0?-b:b;i32 lo=a<b?a:b,hi=a<b?b:a,r=(i32)PW+2*RES;f[0]=lg(r>1?r:1);f[1]=lg(h);f[2]=lg(g);f[3]=(lo<<8)/(hi+1);f[4]=lg(m);f[5]=w<<2;}
DEV i32*round_(int r,i32*c){                                                                     /* 144 steps of 32 butterflies; all three generators start and end with 1 */
 i32*n=c==Mx[0]?Mx[1]:Mx[0];for(int t=0;t<144;t++){int a=xs[0][t],b=xs[1][t],d=xs[2][t];i32 m[8];for(int i=0;i<8;i++)m[i]=((i&4)?-a:a)+((i&2)?-b:b)+((i&1)?-d:d);uint32_t e0=0,e1=0;
  for(int j=0;j<32;j++){i32 g=m[CB[j]],u=c[2*j],v=c[2*j+1],p=u+g,q=v-g;if(q>p){p=q;e0|=1u<<j;}n[j]=p;p=u-g;q=v+g;if(q>p){p=q;e1|=1u<<j;}n[j+32]=p;}
  dec[r*144+t][0]=e0;dec[r*144+t][1]=e1;i32*z=c;c=n;n=z;}return c;}
DEV int trace(int hi,int lo,int s,int out){for(int t=hi-1;t>=lo;t--){if(out&&t>=144&&t<288)bits[t-144]=s>>5;s=((s&31)<<1)|((dec[t][s>>5]>>(s&31))&1);}return s;}
DEV int best(const i32*c){int b=0;for(int i=1;i<64;i++)if(c[i]>c[b])b=i;return b;}
DEV void peek(const i32*c,i32*f){int b=best(c);i32 s2=-(1<<30),s=0;for(int i=0;i<64;i++){s+=c[i];if(i!=b&&c[i]>s2)s2=c[i];}uint32_t a=0;for(int i=0;i<432;i++){int v=((int8_t*)xs)[i];a+=v<0?-v:v;}f[0]=c[b]*1024/(i32)(a+1);f[1]=(c[b]-s2)<<4;f[2]=(c[b]-(s>>6))<<2;f[3]=(trace(144,0,b,0)==b)<<8;f[4]=lg(a);}
DEV i32*first_round(void){for(int j=0;j<64;j++)Mx[0][j]=0;return round_(0,Mx[0]);}
DEV void finish(i32*c){c=round_(1,c);c=round_(2,c);trace(432,144,best(c),1);}
#ifdef SELECTOR                                                                                     /* 6 classifiers: simple, any, check, more, after round one (simple), after round one (attempt); NW inputs each, weights and thresholds from rx.py */
DEV i32 judge(int n,const i32*f){i32 o=0;for(int j=0;j<HID;j++){i32 s=B1[n][j];for(int i=0;i<13;i++)s+=W1[n][j][i]*f[i];if(!TANH)return s;i32 a=(s<0?-s:s)>>8,t;if(a>=1023)t=4096;else{int i=a>>3;t=TAB[i]+((a&7)*(TAB[i+1]-TAB[i])>>3);}o+=W2[n][j]*(s<0?-t:t);}return o+B2[n];}
DEV int crc_ok(const uint8_t*c){for(int i=0;i<144;i++)if(bits[i]!=c[i])return 0;return 1;}          /* stands for the CRC check, whose cost is left out */
DEV int decode(int n,const i32*f,int nf,const uint8_t*c,int*path){i32 g[13]={0};for(int i=0;i<nf;i++)g[i]=f[i];TICK(3)i32*m=first_round();TOCK(3)path[0]++;TICK(4)peek(m,g+nf);TOCK(4)TICK(2)i32 v=judge(n,g);TOCK(2)if(v<TH[n])return 0;TICK(5)finish(m);TOCK(5)path[1]++;return crc_ok(c);}
/* -> 1 if the block is correct; path: first rounds, full decodings, joint attempts */
DEV int receive(const int16_t(*y)[2],const uint8_t*k,i32 n0,const int16_t(*rn)[4][2],const uint8_t*c,int*path){
 i32 f[13]={0},g[13],m;int a0,a1;TICK(0)uint32_t S=simple(y,k,&m);TOCK(0)TICK(1)feat1(y,S,m,n0,f);TOCK(1)TICK(2)a0=judge(0,f)>=TH[0];TOCK(2)if(a0&&decode(4,f,8,c,path))return 1;
 TICK(2)a1=judge(1,f)>=TH[1];TOCK(2)if(!a1)return 0;
 for(int t=0;t<4;t++){TICK(6)joint_attempt(y,k,n0,rn[t]);TOCK(6)path[2]++;TICK(7)load(LL,&m);feat2(m,g);TOCK(7)for(int i=6;i<13;i++)g[i]=0;TICK(2)a0=judge(2,g)>=TH[2];TOCK(2)if(a0&&decode(5,g,6,c,path))return 1;
  if(t<3){i32 u[13];for(int i=0;i<7;i++)u[i]=f[i];for(int i=0;i<6;i++)u[7+i]=g[i];TICK(2)a1=judge(3,u)>=TH[3];TOCK(2)if(!a1)return 0;}}
 return 0;}
#endif
DEV void one(const int16_t*y_,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o){const int16_t(*y)[2]=(const int16_t(*)[2])y_;for(int i=0;i<432;i++)((int8_t*)xs)[i]=0;    /* bits that are not sent */
 int32_t m;uint32_t S=simple(y,k,&m);feat1(y,S,m,n0[0],o);int32_t*p=first_round();peek(p,o+8);finish(p);int e=0;for(int i=0;i<144;i++)e+=bits[i]!=c[i];o[13]=!e;
 for(int t=0;t<4;t++){int32_t*q=o+14+12*t;joint_attempt(y,k,n0[0],(const int16_t(*)[2])(rn+8*t));load(LL,&m);feat2(m,q);p=first_round();peek(p,q+6);finish(p);e=0;for(int i=0;i<144;i++)e+=bits[i]!=c[i];q[11]=!e;}}
};

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <stdio.h>
#define OK_(x) {cudaError_t e=x;if(e){fprintf(stderr,"cuda: %s\n",cudaGetErrorString(e));exit(1);}}
__global__ void kern(int n,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o){int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=n)return;S_ s;s.one(y+(size_t)b*YN,k+(size_t)b*KN,n0+(size_t)b*NN,rn+(size_t)b*RN,c+(size_t)b*CN,o+(size_t)b*W_);}
template<class T>static T*up(const T*p,size_t n){T*d;OK_(cudaMalloc(&d,n*sizeof(T)));OK_(cudaMemcpy(d,p,n*sizeof(T),cudaMemcpyHostToDevice));return d;}
extern "C" void go(int n,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o){static int set=0;if(!set){OK_(cudaDeviceSetLimit(cudaLimitStackSize,sizeof(S_)+8192));set=1;}
 size_t N=n;int16_t*a=up(y,N*YN),*r=up(rn,N*RN);uint8_t*b=up(k,N*KN),*d=up(c,N*CN);int32_t*e=up(n0,N*NN),*f;OK_(cudaMalloc(&f,N*W_*4));kern<<<(n+63)/64,64>>>(n,a,b,e,r,d,f);OK_(cudaGetLastError());OK_(cudaDeviceSynchronize());OK_(cudaMemcpy(o,f,N*W_*4,cudaMemcpyDeviceToHost));cudaFree(a);cudaFree(r);cudaFree(b);cudaFree(d);cudaFree(e);cudaFree(f);}
#else
extern "C" void go(int n,const int16_t*y,const uint8_t*k,const int32_t*n0,const int16_t*rn,const uint8_t*c,int32_t*o){for(size_t b=0;b<n;b++){S_*s=(S_*)malloc(sizeof(S_));s->one(y+b*YN,k+b*KN,n0+b*NN,rn+b*RN,c+b*CN,o+b*W_);free(s);}}
#endif
