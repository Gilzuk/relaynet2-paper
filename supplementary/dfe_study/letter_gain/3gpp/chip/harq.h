/* Second transmission of an NB-IoT block (same coded bits): reliabilities of both copies over their noise estimates, added. After rx.h. */
static i32 OLD[320],NEW[320],SUM[320];
static void put(i32*d,const i32*l,i32 v,i32 n0){if(v<n0)v=n0;if(v<200)v=200;i32 q=(1<<28)/v;if(q>(1<<18))q=1<<18;for(int i=0;i<320;i++){i64 z=((i64)l[i]*q)>>20;d[i]=z>4000000?4000000:z<-4000000?-4000000:z;}}
static i32 noise_joint(void){i32 r=(i32)PW+2*RES;if(r<1)r=1;return (r/160)<<4;}                       /* fit of the joint attempt, Q20 */
#ifndef NW_
#define NW_ 1
#endif
static i32 noise_simple(uint32_t S,const i32*f){                                                      /* interference as noise: known elements and decisions of the data elements (as in feat1) */
 uint32_t r=0,h=0;for(int i=0;i<8;i++){const int16_t*g=H12[SCI[i]];int a=RP[i][0]-(g[0]*181>>7),b=RP[i][1]-(g[1]*181>>7);a>>=3;b>>=3;r+=(uint32_t)(a*a+b*b)>>2;}
 for(int i=0;i<160;i++){const int16_t*g=H12[SCI[i+8]];h+=(uint32_t)(g[0]*g[0]+g[1]*g[1])>>8;}
 i32 a=r*8/5,d=(i32)(PW+h)-(i32)((S>>7)*181);if(d<0)d=0;d=(d/160)<<4;return NW_==0?1<<20:NW_==1?a:NW_==2?d:(a*5+d*160)/165;}
/* sum of both copies to 6 bits for the decoder; spread and weak ones as in feat1, on the sum */
static i32 load2(i32*sp,i32*weak){uint64_t t=0;for(int i=0;i<320;i++){i32 v=OLD[i]+NEW[i];SUM[i]=v;t+=v<0?-v:v;}i32 m=t/320+1,q=(12<<20)/m,w=0;uint32_t s=0;int k=0;while((m>>k)>65535)k++;
 for(int i=0;i<320;i++){i32 v=SUM[i],a=v<0?-v:v,z=(i32)(((i64)v*q)>>20);((int8_t*)xs)[RMI[i]]=z>31?31:z<-31?-31:z;i32 d=(i32)(((i64)(a-m)*q)>>18);if(d>4095)d=4095;s+=(uint32_t)(d*d)>>2;w+=a<m>>2;}*sp=lg(s);*weak=w<<2;return m;}
