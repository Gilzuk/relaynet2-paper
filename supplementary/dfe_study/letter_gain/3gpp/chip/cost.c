/* Clock cycles of the parts of the NB-IoT receiver that the selector works with, integers only: simple receiver, features before decoding, one network (NI = 13 inputs, the largest of the selector, 16 tanh units), the linear rule, one round of the tail-biting decoder, its peek features, traceback. See cost.py. */
#define OWN_MAIN
#include "../../cortex_m4/main.c"
#include "blocks.h"          /* NB blocks: Y[b][168][2] (Q11), XK[b][8] known symbols, PIN[3][8] (Q12), BAS[12][3] (Q12), SCI[168], RMI[320], W1, B1, W2, TAB, expected bits */
static int16_t H12[12][2];static int32_t zr[320];static int8_t x[3][144];static int32_t M[2][64];static uint32_t dec[432][2];static uint8_t bits[144];
__attribute__((noinline))static int32_t simple(const int16_t(*y)[2],const uint8_t*k){                     /* pilots -> channel on 12 subcarriers -> matched samples; returns the mean size */
 int32_t r[8][2],h[3][2];for(int i=0;i<8;i++){int a=y[i][0],b=y[i][1],s0=k[i]<2,s1=!(k[i]&1);int p=s0?a:-a,q=s0?b:-b,u=s1?b:-b,v=s1?-a:a;r[i][0]=p+u;r[i][1]=q+v;}   /* y conj(x) sqrt 2 */
 for(int j=0;j<3;j++)for(int f=0;f<2;f++){int32_t s=0;for(int i=0;i<8;i++)s+=PIN[j][i]*r[i][f];h[j][f]=s>>12;}
 for(int c=0;c<12;c++)for(int f=0;f<2;f++)H12[c][f]=(BAS[c][0]*h[0][f]+BAS[c][1]*h[1][f]+BAS[c][2]*h[2][f])>>12;
 uint32_t m=0;for(int i=0;i<160;i++){int a=y[i+8][0],b=y[i+8][1];const int16_t*g=H12[SCI[i+8]];int32_t u=(a*g[0]+b*g[1])>>8,v=(b*g[0]-a*g[1])>>8;zr[2*i]=u;zr[2*i+1]=v;m+=(u<0?-u:u)+(v<0?-v:v);}
 int32_t t=m/320+1,q=(12<<20)/t;for(int i=0;i<320;i++){int32_t v=(zr[i]>>2)*q>>18;((int8_t*)x)[RMI[i]]=v>31?31:v<-31?-31:v;}return t;}
static int32_t lg(uint32_t v){if(!v)v=1;int e=31-__builtin_clz(v);uint32_t f=e>8?v>>(e-8):v<<(8-e);return (e<<8)+(int32_t)(f-256);}   /* about 256 log2 v */
__attribute__((noinline))static void features(const int16_t(*y)[2],int32_t m,int32_t*f){
 uint32_t p=0,s=0,q=0,h=0,w=0;for(int i=0;i<160;i++){int a=y[i+8][0],b=y[i+8][1];uint32_t e=(uint32_t)(a*a+b*b)>>8;p+=e;q+=(e>>4)*(e>>4)>>6;const int16_t*g=H12[SCI[i+8]];h+=(uint32_t)(g[0]*g[0]+g[1]*g[1])>>8;}
 for(int i=0;i<320;i++){int32_t a=zr[i]<0?-zr[i]:zr[i],d=(a-m)>>3;s+=(uint32_t)(d*d)>>4;w+=a<m>>2;}
 uint32_t r=0;for(int i=0;i<8;i++){const int16_t*g=H12[SCI[i]];int a=y[i][0]-g[0],b=y[i][1]-g[1];r+=(uint32_t)(a*a+b*b)>>4;}
 int32_t dd=(int32_t)(p+h/2)-(int32_t)(2*m);f[0]=lg(h);f[1]=lg(r);f[2]=lg(p);f[3]=lg(dd>0?dd:1);f[4]=lg(m);f[5]=lg(s);f[6]=lg(q);f[7]=w<<2;}
__attribute__((noinline))static int32_t net(const int32_t*f){int32_t o=0;for(int j=0;j<16;j++){int32_t s=B1[j];for(int i=0;i<NI;i++)s+=W1[j][i]*f[i];int32_t a=s<0?-s:s,t;a>>=8;if(a>=1023)t=4096;else{int i=a>>3;t=TAB[i]+((a&7)*(TAB[i+1]-TAB[i])>>3);}o+=W2[j]*(s<0?-t:t);}return o;}
__attribute__((noinline))static int32_t lin(const int32_t*f){int32_t s=B1[0];for(int i=0;i<NI;i++)s+=W1[0][i]*f[i];return s;}   /* the linear rule: same inputs, one weighted sum */
__attribute__((noinline))static int32_t*round_(int r,int32_t*c){                                             /* 144 steps of 32 butterflies; all three generators start and end with 1 */
 int32_t*n=c==M[0]?M[1]:M[0];for(int t=0;t<144;t++){int a=x[0][t],b=x[1][t],d=x[2][t];int32_t m[8];for(int i=0;i<8;i++)m[i]=((i&4)?-a:a)+((i&2)?-b:b)+((i&1)?-d:d);uint32_t e0=0,e1=0;
  for(int j=0;j<32;j++){int32_t g=m[CB[j]],u=c[2*j],v=c[2*j+1],p=u+g,q=v-g;if(q>p){p=q;e0|=1u<<j;}n[j]=p;p=u-g;q=v+g;if(q>p){p=q;e1|=1u<<j;}n[j+32]=p;}
  dec[r*144+t][0]=e0;dec[r*144+t][1]=e1;int32_t*z=c;c=n;n=z;}return c;}
__attribute__((noinline))static int trace(int hi,int lo,int s,int out){for(int t=hi-1;t>=lo;t--){if(out&&t>=144&&t<288)bits[t-144]=s>>5;s=((s&31)<<1)|((dec[t][s>>5]>>(s&31))&1);}return s;}
static int best(const int32_t*c){int b=0;for(int i=1;i<64;i++)if(c[i]>c[b])b=i;return b;}
__attribute__((noinline))static void peek(const int32_t*c,int32_t*f){int b=best(c);int32_t s2=-1<<30,s=0;for(int i=0;i<64;i++){s+=c[i];if(i!=b&&c[i]>s2)s2=c[i];}uint32_t a=0;for(int i=0;i<432;i++){int v=((int8_t*)x)[i];a+=v<0?-v:v;}f[0]=c[b]*256/(int32_t)(a+1);f[1]=(c[b]-s2)<<4;f[2]=(c[b]-(s>>6))<<2;f[3]=(trace(144,0,b,0)==b)<<8;f[4]=lg(a);}
int main(void){char o[220];
#ifdef RTL
 __asm__ volatile("csrw 0x320,x0");
#endif
 volatile int32_t sink=0;for(int b=0;b<NB;b++){uint32_t k[8],i[8];int32_t f[NI]={0},g[8]={0};for(int j=0;j<432;j++)((int8_t*)x)[j]=0;
  tic();int32_t m=simple(Y[b],XK[b]);i[0]=toc();k[0]=cy;tic();features(Y[b],m,f);i[1]=toc();k[1]=cy;tic();sink+=net(f);i[2]=toc();k[2]=cy;tic();sink+=lin(f);i[7]=toc();k[7]=cy;for(int j=0;j<64;j++)M[0][j]=0;
  tic();int32_t*c=round_(0,M[0]);i[3]=toc();k[3]=cy;tic();peek(c,g);i[4]=toc();k[4]=cy;tic();c=round_(1,c);c=round_(2,c);i[5]=toc();k[5]=cy;tic();trace(432,144,best(c),1);i[6]=toc();k[6]=cy;
  int e=0;for(int j=0;j<144;j++)e+=bits[j]!=BITS[b][j];snprintf(o,sizeof o,"%d %d %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu\n",b,e,(unsigned long)i[0],(unsigned long)i[1],(unsigned long)i[2],(unsigned long)i[3],(unsigned long)i[4],(unsigned long)i[5],(unsigned long)i[6],(unsigned long)i[7],(unsigned long)k[0],(unsigned long)k[1],(unsigned long)k[2],(unsigned long)k[3],(unsigned long)k[4],(unsigned long)k[5],(unsigned long)k[6],(unsigned long)k[7]);sh(4,o);}return 0;}
