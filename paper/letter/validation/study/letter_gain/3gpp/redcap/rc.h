/* RedCap receiver in integers: one PDSCH packet over NB resource blocks, each handled like an NB-IoT block by ../chip/joint.h (own scaling to power 1, own channels), one LDPC code (5G base graph 2) over all. Tables from rc.py. */
#define NPI 12
#define NEL 156
#define E1 36
#include "../chip/joint.h"
#define ND (NEL-NPI)
static i32 LS[NB_][2*ND];static int8_t in_[NCOL*ZC];static int16_t post[NCOL*ZC];static int8_t msg[NEDGE*ZC];static uint8_t hard[NCOL*ZC];
static i32 lg(uint32_t v){if(!v)v=1;int e=31-__builtin_clz(v);uint32_t f=e>8?v>>(e-8):v<<(8-e);return (e<<8)+(i32)(f-256);}
/* reliabilities of one resource block over its noise estimate v (Q20), into LS */
static void put(int b,const i32*l,i32 v){i32 q=(1<<28)/(v<200?200:v);if(q>(1<<18))q=1<<18;for(int i=0;i<2*ND;i++){i64 z=((i64)l[i]*q)>>20;LS[b][i]=z>4000000?4000000:z<-4000000?-4000000:z;}}
static i32 simple(int b,const int16_t(*y)[2],const uint8_t*k,i32 n0,i32*f){                          /* interference as noise; returns its noise estimate */
 i32 r[NPI][2],h[3][2],H[12][2];for(int i=0;i<NPI;i++){int a=y[i][0],c=y[i][1],s0=k[i]<2,s1=!(k[i]&1),p=s0?a:-a,q=s0?c:-c,u=s1?c:-c,v=s1?-a:a;r[i][0]=p+u;r[i][1]=q+v;}
 for(int j=0;j<3;j++)for(int g=0;g<2;g++){i32 s=0;for(int i=0;i<NPI;i++)s+=PIN[j][i]*r[i][g];h[j][g]=s>>12;}
 uint32_t e=0,w=0;for(int c=0;c<12;c++){for(int g=0;g<2;g++){i32 v=(BAS[c][0]*h[0][g]+BAS[c][1]*h[1][g]+BAS[c][2]*h[2][g])>>12;H[c][g]=v>20000?20000:v<-20000?-20000:v;}w+=(uint32_t)(H[c][0]*H[c][0]+H[c][1]*H[c][1])>>6;}
 for(int i=0;i<NPI;i++){int a=(r[i][0]-(H[SCI[i]][0]*181>>7))>>3,c=(r[i][1]-(H[SCI[i]][1]*181>>7))>>3;e+=(uint32_t)(a*a+c*c)>>2;}                /* 2 |residual|^2, Q24 >> 8 */
 i32 v=e*(16/2)/(NPI-3);if(v<n0)v=n0;i32 z[2*ND];for(int i=0;i<ND;i++){int a=y[i+NPI][0],c=y[i+NPI][1];const i32*g=H[SCI[i+NPI]];z[2*i]=(a*g[0]>>8)+(c*g[1]>>8);z[2*i+1]=(c*g[0]>>8)-(a*g[1]>>8);}put(b,z,v);f[0]=lg(w);f[1]=lg(v);f[2]=lg(n0);return v;}
static i32 load(void){uint64_t s=0;for(int b=0;b<NB_;b++)for(int i=0;i<2*ND;i++)s+=LS[b][i]<0?-LS[b][i]:LS[b][i];i32 m=s/(NB_*2*ND)+1,w=0;for(int i=0;i<NCOL*ZC;i++)in_[i]=0;for(int i=FI0;i<FI1;i++)in_[i]=63;
 for(int b=0;b<NB_;b++)for(int i=0;i<2*ND;i++){i32 z=(i32)(((i64)LS[b][i]*12)/m);if(z>31)z=31;if(z<-31)z=-31;in_[POS[b][i]]=z;w+=(z<0?-z:z)<3;}return w;}
static void start(void){for(int i=0;i<NCOL*ZC;i++)post[i]=in_[i];for(int i=0;i<NEDGE*ZC;i++)msg[i]=0;}
static int iterate(void){                                                                          /* one layered iteration, normalised min-sum (3/4); returns the number of failed checks seen on the way */
 int bad=0;int8_t*m=msg;for(int r=0;r<NROW;r++){int d=RP_[r+1]-RP_[r];const uint8_t*C=EC+RP_[r],*Sh=ES+RP_[r];
  for(int z=0;z<ZC;z++){int16_t*p[12];i32 t[12],m1=127,m2=127,at=0,sg=0,hs=0;for(int e=0;e<d;e++){int q=z+Sh[e];if(q>=ZC)q-=ZC;p[e]=post+C[e]*ZC+q;hs^=*p[e]<0;i32 v=*p[e]-m[e*ZC+z];t[e]=v;sg^=v<0;v=v<0?-v:v;if(v<m1){m2=m1;m1=v;at=e;}else if(v<m2)m2=v;}
   bad+=hs;m1=m1*3>>2;m2=m2*3>>2;for(int e=0;e<d;e++){i32 v=e==at?m2:m1;if(sg^(t[e]<0))v=-v;m[e*ZC+z]=v;v+=t[e];*p[e]=v>2000?2000:v<-2000?-2000:v;}}
  m+=d*ZC;}
 return bad;}
/* up to IT iterations; F: failed checks per iteration. Returns the iterations used; the block is correct if the information bits agree (stands for the CRC) */
static int decode(const uint8_t*c,int*it,i32*F){start();int ok=0,i=0;for(;i<IT;i++){F[i]=iterate();if(!F[i]){i++;break;}}*it=i;ok=1;for(int j=0;j<FI0;j++)if((post[j]<0)!=c[j]){ok=0;break;}for(;i<IT;i++)F[i]=0;return ok;}

