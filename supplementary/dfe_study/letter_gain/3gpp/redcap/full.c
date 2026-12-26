/* The complete RedCap receiver on the chip: decisions, result and cycles per packet, and the cycles of one judgement. See rc_test.py */
#define OWN_MAIN
#include "../../cortex_m4/main.c"
#include "blocks.h"
#include "../rc.h"
#include "../sel.h"
int main(void){char o[120];__asm__ volatile("csrw 0x320,x0");for(int a=0;a<NP_;a++){int p[3]={0};uint32_t c=cyc();int g=receive(Y[a],K[a],N0[a],RN[a],BITS[a],p);c=cyc()-c;snprintf(o,sizeof o,"%d %d %d %d %d %lu\n",a,g,p[0],p[1],p[2],(unsigned long)c);sh(4,o);}
 i32 f[11];for(int i=0;i<11;i++)f[i]=200*i;uint32_t c=cyc();volatile i32 z=judge(1,f);c=cyc()-c;snprintf(o,sizeof o,"J %lu\n",(unsigned long)c);sh(4,o);return 0;}
