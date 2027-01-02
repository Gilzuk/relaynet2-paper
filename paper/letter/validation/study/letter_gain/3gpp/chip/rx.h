/* The complete NB-IoT receiver in integers: simple stage, joint attempts (joint.h), tail-biting decoder in three rounds, selector (features, networks or linear rules, thresholds). Used by the simulation on this computer (rx.py) and by the chip (full.c), so both run the same code.
   Input: samples Q12 of a block scaled to power 1 (gain control), noise floor n0 Q20. */
#include "joint.h"
#ifndef TICK
#define TICK(p)
#define TOCK(p)
#endif
static i32 RP[8][2],zr[320],Mx[2][64];static int16_t H12[12][2];static int8_t xs[3][144];static uint32_t dec[432][2],PW;static uint8_t bits[144];
static i32 lg(uint32_t v){if(!v)v=1;int e=31-__builtin_clz(v);uint32_t f=e>8?v>>(e-8):v<<(8-e);return (e<<8)+(i32)(f-256);}   /* about 256 log2 v */
static i32 load(const i32*v,i32*mean){uint32_t s=0;for(int i=0;i<320;i++)s+=v[i]<0?-v[i]:v[i];i32 m=s/320+1,q=(12<<20)/m;for(int i=0;i<320;i++){i32 z=(v[i]>>2)*q>>18;((int8_t*)xs)[RMI[i]]=z>31?31:z<-31?-31:z;}*mean=m;return s;}   /* reliabilities to 6 bits */
static uint32_t simple(const int16_t(*y)[2],const uint8_t*k,i32*m){
 i32 h[3][2];for(int i=0;i<8;i++){int a=y[i][0],b=y[i][1],s0=k[i]<2,s1=!(k[i]&1),p=s0?a:-a,q=s0?b:-b,u=s1?b:-b,v=s1?-a:a;RP[i][0]=p+u;RP[i][1]=q+v;}
 for(int j=0;j<3;j++)for(int f=0;f<2;f++){i32 s=0;for(int i=0;i<8;i++)s+=PIN[j][i]*RP[i][f];h[j][f]=s>>12;}
 for(int c=0;c<12;c++)for(int f=0;f<2;f++){i32 v=(BAS[c][0]*h[0][f]+BAS[c][1]*h[1][f]+BAS[c][2]*h[2][f])>>12;H12[c][f]=v>20000?20000:v<-20000?-20000:v;}
 for(int i=0;i<160;i++){int a=y[i+8][0],b=y[i+8][1];const int16_t*g=H12[SCI[i+8]];zr[2*i]=(a*g[0]>>8)+(b*g[1]>>8);zr[2*i+1]=(b*g[0]>>8)-(a*g[1]>>8);}
 return load(zr,m);}
static void feat1(const int16_t(*y)[2],uint32_t S,i32 m,i32 n0,i32*f){                               /* before anything is decoded */
 uint32_t p=0,q=0,h=0,w=0,s=0,r=0;for(int i=0;i<160;i++){int a=y[i+8][0],b=y[i+8][1];uint32_t e=(uint32_t)(a*a+b*b)>>8;p+=e;e>>=8;q+=e*e;const int16_t*g=H12[SCI[i+8]];h+=(uint32_t)(g[0]*g[0]+g[1]*g[1])>>8;}
 for(int i=0;i<320;i++){i32 a=zr[i]<0?-zr[i]:zr[i],d=(a-m)>>6;s+=(uint32_t)(d*d)>>4;w+=a<m>>2;}
 for(int i=0;i<8;i++){const int16_t*g=H12[SCI[i]];int a=RP[i][0]-(g[0]*181>>7),b=RP[i][1]-(g[1]*181>>7);a>>=3;b>>=3;r+=(uint32_t)(a*a+b*b)>>2;}
 PW=p;i32 dd=(i32)(p+h)-(i32)((S>>7)*181);f[0]=lg(h);f[1]=lg(r);f[2]=lg(n0);f[3]=lg(dd>1?dd:1);f[4]=lg(m);f[5]=lg(s);f[6]=lg(q);f[7]=w<<2;}
static void feat2(i32 m,i32*f){                                                                     /* after a joint attempt, before its decoding: fit, both powers, angle between the cells modulo 90 degrees, reliabilities */
 uint32_t h=0,g=0,w=0;i32 a=0,b=0;for(int c=0;c<12;c++){h+=(uint32_t)(HT[c][0]*HT[c][0]+HT[c][1]*HT[c][1])>>6;g+=(uint32_t)(GT[c][0]*GT[c][0]+GT[c][1]*GT[c][1])>>6;a+=(HT[c][0]*GT[c][0]+HT[c][1]*GT[c][1])>>8;b+=(HT[c][0]*GT[c][1]-HT[c][1]*GT[c][0])>>8;}
 for(int i=0;i<320;i++){i32 v=LL[i]<0?-LL[i]:LL[i];w+=v<m>>2;}a=a<0?-a:a;b=b<0?-b:b;i32 lo=a<b?a:b,hi=a<b?b:a,r=(i32)PW+2*RES;f[0]=lg(r>1?r:1);f[1]=lg(h);f[2]=lg(g);f[3]=(lo<<8)/(hi+1);f[4]=lg(m);f[5]=w<<2;}
static i32*round_(int r,i32*c){                                                                     /* 144 steps of 32 butterflies; all three generators start and end with 1 */
 i32*n=c==Mx[0]?Mx[1]:Mx[0];for(int t=0;t<144;t++){int a=xs[0][t],b=xs[1][t],d=xs[2][t];i32 m[8];for(int i=0;i<8;i++)m[i]=((i&4)?-a:a)+((i&2)?-b:b)+((i&1)?-d:d);uint32_t e0=0,e1=0;
  for(int j=0;j<32;j++){i32 g=m[CB[j]],u=c[2*j],v=c[2*j+1],p=u+g,q=v-g;if(q>p){p=q;e0|=1u<<j;}n[j]=p;p=u-g;q=v+g;if(q>p){p=q;e1|=1u<<j;}n[j+32]=p;}
  dec[r*144+t][0]=e0;dec[r*144+t][1]=e1;i32*z=c;c=n;n=z;}return c;}
static int trace(int hi,int lo,int s,int out){for(int t=hi-1;t>=lo;t--){if(out&&t>=144&&t<288)bits[t-144]=s>>5;s=((s&31)<<1)|((dec[t][s>>5]>>(s&31))&1);}return s;}
static int best(const i32*c){int b=0;for(int i=1;i<64;i++)if(c[i]>c[b])b=i;return b;}
static void peek(const i32*c,i32*f){int b=best(c);i32 s2=-(1<<30),s=0;for(int i=0;i<64;i++){s+=c[i];if(i!=b&&c[i]>s2)s2=c[i];}uint32_t a=0;for(int i=0;i<432;i++){int v=((int8_t*)xs)[i];a+=v<0?-v:v;}f[0]=c[b]*1024/(i32)(a+1);f[1]=(c[b]-s2)<<4;f[2]=(c[b]-(s>>6))<<2;f[3]=(trace(144,0,b,0)==b)<<8;f[4]=lg(a);}
static i32*first_round(void){for(int j=0;j<64;j++)Mx[0][j]=0;return round_(0,Mx[0]);}
static void finish(i32*c){c=round_(1,c);c=round_(2,c);trace(432,144,best(c),1);}
#ifdef SELECTOR                                                                                     /* 6 classifiers: simple, any, check, more, after round one (simple), after round one (attempt); NW inputs each, weights and thresholds from rx.py */
static i32 judge(int n,const i32*f){i32 o=0;for(int j=0;j<HID;j++){i32 s=B1[n][j];for(int i=0;i<13;i++)s+=W1[n][j][i]*f[i];if(!TANH)return s;i32 a=(s<0?-s:s)>>8,t;if(a>=1023)t=4096;else{int i=a>>3;t=TAB[i]+((a&7)*(TAB[i+1]-TAB[i])>>3);}o+=W2[n][j]*(s<0?-t:t);}return o+B2[n];}
static int crc_ok(const uint8_t*c){for(int i=0;i<144;i++)if(bits[i]!=c[i])return 0;return 1;}          /* stands for the CRC check, whose cost is left out */
static int decode(int n,const i32*f,int nf,const uint8_t*c,int*path){i32 g[13]={0};for(int i=0;i<nf;i++)g[i]=f[i];TICK(3)i32*m=first_round();TOCK(3)path[0]++;TICK(4)peek(m,g+nf);TOCK(4)TICK(2)i32 v=judge(n,g);TOCK(2)if(v<TH[n])return 0;TICK(5)finish(m);TOCK(5)path[1]++;return crc_ok(c);}
/* -> 1 if the block is correct; path: first rounds, full decodings, joint attempts */
static int receive(const int16_t(*y)[2],const uint8_t*k,i32 n0,const int16_t(*rn)[4][2],const uint8_t*c,int*path){
 i32 f[13]={0},g[13],m;int a0,a1;TICK(0)uint32_t S=simple(y,k,&m);TOCK(0)TICK(1)feat1(y,S,m,n0,f);TOCK(1)TICK(2)a0=judge(0,f)>=TH[0];TOCK(2)if(a0&&decode(4,f,8,c,path))return 1;
 TICK(2)a1=judge(1,f)>=TH[1];TOCK(2)if(!a1)return 0;
 for(int t=0;t<4;t++){START(t)TICK(6)joint_attempt(y,k,n0,rn[t]);TOCK(6)path[2]++;TICK(7)load(LL,&m);feat2(m,g);TOCK(7)for(int i=6;i<13;i++)g[i]=0;TICK(2)a0=judge(2,g)>=TH[2];TOCK(2)if(a0&&decode(5,g,6,c,path))return 1;
  if(t<3){i32 u[13];for(int i=0;i<7;i++)u[i]=f[i];for(int i=0;i<6;i++)u[7+i]=g[i];TICK(2)a1=judge(3,u)>=TH[3];TOCK(2)if(!a1)return 0;}}
 return 0;}
#endif

