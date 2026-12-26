/* Clock cycles of the parts of the RedCap receiver, see parts.py */
#define OWN_MAIN
#include "../../cortex_m4/main.c"
#include "blocks.h"
#include "../rc.h"
int main(void){char o[160];__asm__ volatile("csrw 0x320,x0");for(int a=0;a<NP_;a++){i32 f[3];uint32_t c=cyc(),t[5];for(int b=0;b<NB_;b++)simple(b,Y[a][b],K[a][b],N0[a][b],f);t[0]=cyc()-c;c=cyc();load();t[1]=cyc()-c;c=cyc();start();t[2]=cyc()-c;c=cyc();int bad=iterate();t[3]=cyc()-c;c=cyc();for(int b=0;b<NB_;b++)joint_attempt(Y[a][b],K[a][b],N0[a][b],RN[a][b]);t[4]=cyc()-c;
 snprintf(o,sizeof o,"%d %d %lu %lu %lu %lu %lu\n",a,bad,(unsigned long)t[0],(unsigned long)t[1],(unsigned long)t[2],(unsigned long)t[3],(unsigned long)t[4]);sh(4,o);}return 0;}
