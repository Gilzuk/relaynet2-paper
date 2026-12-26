/* Clock cycles of one joint attempt (joint.h): random starts, refinement, reliabilities. See joint_cost.py. */
#define OWN_MAIN
#include "../../cortex_m4/main.c"
#include "blocks.h"
#include "joint.h"
int main(void){char o[90];
#ifdef RTL
 __asm__ volatile("csrw 0x320,x0");
#endif
 for(int b=0;b<NB;b++){tic();joint_attempt(Y[b],XK[b],N0[b],RN[b]);uint32_t i=toc(),k=cy;uint32_t h=0;for(int j=0;j<320;j++)h=h*31+(uint32_t)LL[j];snprintf(o,sizeof o,"%d %lu %lu %lu\n",b,(unsigned long)h,(unsigned long)i,(unsigned long)k);sh(4,o);}return 0;}
