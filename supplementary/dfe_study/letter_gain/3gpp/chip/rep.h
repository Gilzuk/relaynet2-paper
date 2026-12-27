/* NB-IoT block sent in R copies. Copies with the same scrambling (4 in a row, TS 36.211, 10.2.3.1) are averaged into one group (average); a group is then like one block (rx.h). For N > 1 groups: channel estimates smoothed over W groups, reliabilities over their noise added over all groups. */
static const int32_t(*H_INIT)[2];
#include "rx.h"
static i32 HG[512][3][2],HS[512][3][2],VG[512],ACC[320];static i32 LSV[512][320];
static void average(const int16_t(*y)[2],const uint8_t*k,i32(*a)[2]){for(int i=0;i<8;i++){int p=y[i][0],q=y[i][1],s0=k[i]<2,s1=!(k[i]&1),u=s0?p:-p,v=s0?q:-q,x=s1?q:-q,z=s1?-p:p;a[i][0]+=u+x;a[i][1]+=v+z;}for(int i=8;i<168;i++){a[i][0]+=y[i][0];a[i][1]+=y[i][1];}}
static void pilots(int g,const int16_t(*y)[2],const uint8_t*k){                                        /* channel (constant, slope, curvature) and residual of one group */
 i32 r[8][2],e=0;for(int i=0;i<8;i++){int a=y[i][0],b=y[i][1],s0=k[i]<2,s1=!(k[i]&1),p=s0?a:-a,q=s0?b:-b,u=s1?b:-b,v=s1?-a:a;r[i][0]=p+u;r[i][1]=q+v;}
 for(int j=0;j<3;j++)for(int f=0;f<2;f++){i32 s=0;for(int i=0;i<8;i++)s+=PIN[j][i]*r[i][f];HG[g][j][f]=s>>8;}
 for(int i=0;i<8;i++){int c=SCI[i];i32 d[2];for(int f=0;f<2;f++){i32 h=(i32)(((i64)BAS[c][0]*HG[g][0][f]+(i64)BAS[c][1]*HG[g][1][f]+(i64)BAS[c][2]*HG[g][2][f])>>16);d[f]=(r[i][f]-(h*181>>7))>>3;}e+=(d[0]*d[0]+d[1]*d[1])>>2;}VG[g]=e*8/5;}
/* smoothing: sc, gain of each group Q12 (sample = gain x received) */
static void smooth(int N,int W,const i32*sc){for(int a=0;a<N;a+=W){int b=a+W>N?N:a+W;i64 s[3][2]={{0}},v=0;for(int g=a;g<b;g++){i32 iv=(1<<24)/sc[g];for(int j=0;j<3;j++)for(int f=0;f<2;f++)s[j][f]+=((i64)HG[g][j][f]*iv)>>4;v+=(((i64)VG[g]*iv)>>12)*iv>>8;}int n=b-a;
  for(int g=a;g<b;g++){for(int j=0;j<3;j++)for(int f=0;f<2;f++)HS[g][j][f]=(i32)(((s[j][f]/n)*sc[g])>>20);i64 z=(((v/n)*sc[g])>>12)*sc[g]>>16;VG[g]=z>(1<<21)?1<<21:z;}}}
static void add(int g,const i32*l,i32 v,i32 n0,int old){if(v<n0)v=n0;if(v<200)v=200;i32 q=(1<<28)/v;if(q>(1<<18))q=1<<18;i32*d=LSV[g];for(int i=0;i<320;i++){i64 z=((i64)l[i]*q)>>14;i32 w=z>4000000?4000000:z<-4000000?-4000000:z;ACC[i]+=w-(old?d[i]:0);d[i]=w;}}
static i32 load3(i32*sp,i32*weak){uint64_t t=0;for(int i=0;i<320;i++)t+=ACC[i]<0?-ACC[i]:ACC[i];i32 m=t/320+1,w=0;uint32_t s=0;i64 q=((i64)12<<32)/m;for(int i=0;i<320;i++){i32 v=ACC[i],a=v<0?-v:v,z=(i32)((v*q)>>32);((int8_t*)xs)[RMI[i]]=z>31?31:z<-31?-31:z;i32 d=(i32)(((a-m)*q)>>30);if(d>4095)d=4095;s+=(uint32_t)(d*d)>>2;w+=a<m>>2;}*sp=lg(s);*weak=w<<2;return m;}
static void group(int g,const int16_t(*y)[2],const uint8_t*k,i32 n0,i32*f){                          /* simple stage of one group with the smoothed channel; adds its features */
 i32 m,u[8];simple(y,k,&m);for(int c=0;c<12;c++)for(int e=0;e<2;e++){i32 v=(i32)(((i64)BAS[c][0]*HS[g][0][e]+(i64)BAS[c][1]*HS[g][1][e]+(i64)BAS[c][2]*HS[g][2][e])>>16);H12[c][e]=v>20000?20000:v<-20000?-20000:v;}
 uint32_t s=0;for(int i=0;i<160;i++){int a=y[i+8][0],b=y[i+8][1];const int16_t*h=H12[SCI[i+8]];zr[2*i]=(a*h[0]>>8)+(b*h[1]>>8);zr[2*i+1]=(b*h[0]>>8)-(a*h[1]>>8);}for(int i=0;i<320;i++)s+=zr[i]<0?-zr[i]:zr[i];
 feat1(y,s,s/320+1,n0,u);for(int i=0;i<8;i++)f[i]+=u[i];i32 t[320];for(int i=0;i<320;i++)t[i]=(zr[i]*181)>>7;add(g,t,VG[g],n0,0);}
/* the samples as the search needs them: the other cell's symbols on the known elements change from copy to copy, so there it gets the first copy alone (z), not the average */
static int16_t YJ[168][2];static void view(const int16_t(*y)[2],const int16_t(*z)[2]){for(int i=0;i<168;i++)for(int f=0;f<2;f++)YJ[i][f]=i<8?z[i][f]:y[i][f];}
static void attempt(int g,const int16_t(*y)[2],const int16_t(*z)[2],const uint8_t*k,i32 n0,const int16_t(*rn)[2],i32*f){   /* joint attempt on one group, replaces its reliabilities */
 i32 u[6];view(y,z);H_INIT=HS[g];uint32_t p=0;for(int i=8;i<168;i++)p+=(uint32_t)(y[i][0]*y[i][0]+y[i][1]*y[i][1])>>8;PW=p;joint_attempt(YJ,k,n0,rn);H_INIT=0;feat2(1,u);for(int i=0;i<4;i++)f[i]+=u[i];i32 r=(i32)PW+2*RES;if(r<1)r=1;add(g,LL,(r/160)<<4,n0,1);}
