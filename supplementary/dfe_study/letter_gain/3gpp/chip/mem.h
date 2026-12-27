/* NB-IoT receiver that remembers the channels of the last block a search delivered. Integers, same code on this computer and on the chip.
   Memory: six channel values, gain of that block, age in ms: 14 words. The gain control tells the ratio of the gains. The phases of both cells may have changed: ours is measured on the known elements, for the other one four phases are tried. */
static int32_t BT[6][2],MM[6][2],MB[6][2],MA,AGE,HAVE,WARM;static void warm_start(int p,int32_t(*th)[2]);
#define W_INIT WARM
#include "rx.h"
static const int16_t AN[4][2]={{4096,0},{2896,2896},{3784,1567},{1567,3784}};
static void warm_start(int p,i32(*th)[2]){for(int j=0;j<3;j++){if(p<2)for(int f=0;f<2;f++)th[j][f]=MM[j][f];i32 a=MM[j+3][0]>>2,b=MM[j+3][1]>>2;th[j+3][0]=(a*AN[p][0]-b*AN[p][1])>>10;th[j+3][1]=(a*AN[p][1]+b*AN[p][0])>>10;}}
/* after simple(): memory brought to the gain and phase of this block; f: memory there, age, misfit of the remembered own channel on the known elements, strength of the other cell */
static void recall(i32 amp,i32*f){f[0]=f[1]=f[2]=f[3]=0;if(!HAVE)return;i32 r=(i32)(((i64)MA<<12)/(amp>0?amp:1));
 for(int j=0;j<6;j++)for(int g=0;g<2;g++){i64 v=((i64)MB[j][g]*r)>>12;MM[j][g]=v>200000?200000:v<-200000?-200000:v;}
 i32 P[8][2],cr=0,ci=0;for(int i=0;i<8;i++){int c=SCI[i];for(int g=0;g<2;g++)P[i][g]=((i32)(((i64)BAS[c][0]*MM[0][g]+(i64)BAS[c][1]*MM[1][g]+(i64)BAS[c][2]*MM[2][g])>>16)*181)>>7;cr+=(RP[i][0]*P[i][0]+RP[i][1]*P[i][1])>>10;ci+=(RP[i][1]*P[i][0]-RP[i][0]*P[i][1])>>10;}
 while(cr>30000||cr<-30000||ci>30000||ci<-30000){cr>>=1;ci>>=1;}i32 m=isq((uint32_t)(cr*cr+ci*ci));if(m<1){m=1;cr=1;ci=0;}cr=cr*4096/m;ci=ci*4096/m;
 for(int j=0;j<3;j++){i32 a=MM[j][0]>>2,b=MM[j][1]>>2;MM[j][0]=(a*(cr>>1)-b*(ci>>1))>>9;MM[j][1]=(a*(ci>>1)+b*(cr>>1))>>9;}
 uint32_t e=0,w=0;for(int i=0;i<8;i++){i32 a=(P[i][0]*(cr>>2)-P[i][1]*(ci>>2))>>10,b=(P[i][0]*(ci>>2)+P[i][1]*(cr>>2))>>10;a=(RP[i][0]-a)>>3;b=(RP[i][1]-b)>>3;e+=(uint32_t)(a*a+b*b)>>2;}
 for(int j=3;j<6;j++){i32 a=MM[j][0]>>6,b=MM[j][1]>>6;w+=(uint32_t)(a*a+b*b)>>4;}
 f[0]=256;f[1]=lg(AGE);f[2]=lg(e);f[3]=lg(w);}
static void keep(i32 amp){for(int j=0;j<6;j++)for(int g=0;g<2;g++)MB[j][g]=BT[j][g];MA=amp;AGE=0;HAVE=1;}
#ifdef SELECTOR                                                                  /* the six classifiers of rx.h, the first two also see the memory; if there is one, the first attempt starts from it */
static int receive_mem(const int16_t(*y)[2],const uint8_t*k,i32 n0,const int16_t(*rn)[4][2],const uint8_t*c,i32 amp,i32 gap,int*path){
 i32 f[13]={0},g[13],h[13],m;int a0,a1,w=0;AGE+=gap;WARM=0;TICK(0)uint32_t S=simple(y,k,&m);TOCK(0)TICK(1)feat1(y,S,m,n0,f);TOCK(1)TICK(8)recall(amp,f+8);TOCK(8)TICK(2)a0=judge(0,f)>=TH[0];TOCK(2)if(a0&&decode(4,f,8,c,path))return 1;
 TICK(2)a1=judge(1,f)>=TH[1];TOCK(2)if(!a1)return 0;w=HAVE;path[3]+=w;
 for(int t=0;t<4;t++){WARM=w&&!t;TICK(6)joint_attempt(y,k,n0,rn[t-(w&&t)]);TOCK(6)WARM=0;path[2]++;TICK(7)load(LL,&m);feat2(m,g);TOCK(7)for(int i=6;i<13;i++)g[i]=0;TICK(2)a0=judge(2,g)>=TH[2];TOCK(2)if(a0&&decode(5,g,6,c,path)){keep(amp);return 1;}
  if(t<3){for(int i=0;i<7;i++)h[i]=f[i];for(int i=0;i<6;i++)h[7+i]=g[i];TICK(2)a1=judge(3,h)>=TH[3];TOCK(2)if(!a1)return 0;}}
 return 0;}
#endif
