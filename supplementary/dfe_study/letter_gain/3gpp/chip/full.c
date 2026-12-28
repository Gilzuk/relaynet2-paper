/* The complete receiver of rx.h on the chip, selector included: decisions, result and clock cycles per block, and the mean cycles of every part. See full.py. With -DMEMORY: the receiver of mem.h on a sequence of blocks (mem_full.py). */
#define OWN_MAIN
#include "../../cortex_m4/main.c"
static uint32_t acc[9],cnt[9],c9;
#ifdef PARTS
#define TICK(p) c9=cyc();
#define TOCK(p) acc[p]+=cyc()-c9;cnt[p]++;
#endif
#include "blocks.h"
#ifdef MEMORY
#include "mem.h"
#define receive_(b,p) receive_mem(Y[b],XK[b],N0[b],RN[b],BITS[b],AMP[b],GAP[b],p)
#else
#include "rx.h"
#define receive_(b,p) receive(Y[b],XK[b],N0[b],RN[b],BITS[b],p)
#endif
int main(void){char o[120];__asm__ volatile("csrw 0x320,x0");
#ifdef MEMORY
 HAVE=0;
#endif
 for(int b=0;b<NB;b++){int p[4]={0};uint32_t c=cyc();int g=receive_(b,p);c=cyc()-c;snprintf(o,sizeof o,"%d %d %d %d %d %lu\n",b,g,p[0],p[1],p[2],(unsigned long)c);sh(4,o);}
#ifdef PARTS
 for(int i=0;i<9;i++){snprintf(o,sizeof o,"P %d %lu %lu\n",i,(unsigned long)acc[i],(unsigned long)cnt[i]);sh(4,o);}
#endif
 return 0;}
