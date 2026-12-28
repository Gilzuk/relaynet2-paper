/* Better starts of the joint attempt (included by joint.h if STARTS is defined, hook W_INIT). The starts of the letter assume that the other cell is flat over the 12 subcarriers and trust the known elements for the own channel. Here attempt ATT and start p use 12 stored numbers (Q12):
   0: level of the other cell, 1 to 4: its slope and curvature (complex), both relative to the guess of joint.h; 5: share of the own slope and curvature taken from the known elements (0.5 in the letter); 6 to 11: added to the own level, slope and curvature, relative to the level of the other cell, because it disturbs the known elements. */
static int32_t BT[6][2],ATT;static void warm_start(int p,int32_t(*th)[2]);
#define W_INIT 1
static void warm_start(int p,int32_t(*th)[2]){const int16_t*z=ZT[ATT][p];int32_t a=(th[3][0]>>2)*z[0]>>10,b=(th[3][1]>>2)*z[0]>>10,g[6][2];th[3][0]=a;th[3][1]=b;a>>=3;b>>=3;
 for(int j=0;j<2;j++){int32_t u=z[1+2*j]>>1,v=z[2+2*j]>>1;th[4+j][0]=(a*u-b*v)>>8;th[4+j][1]=(a*v+b*u)>>8;for(int f=0;f<2;f++)th[1+j][f]=((th[1+j][f]>>3)*z[5])>>9;}
 for(int j=0;j<3;j++){int32_t u=z[6+2*j]>>1,v=z[7+2*j]>>1;th[j][0]+=(a*u-b*v)>>8;th[j][1]+=(a*v+b*u)>>8;}
 for(int j=0;j<6;j++)for(int f=0;f<2;f++)th[j][f]=th[j][f]>262143?262143:th[j][f]<-262143?-262143:th[j][f];}
