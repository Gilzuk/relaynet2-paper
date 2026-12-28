/* Bare-metal harness. RISC-V: QEMU virt, RV32IMAFC, instruction counter (instret). Arm: QEMU mps2-an386 (Cortex-M4F) with -icount shift=0, where SysTick (25 MHz) advances by one tick per 40 instructions. */
#include <stdio.h>
#include <stdint.h>
#ifdef OWN_MAIN                                          /* harness only: used by ../3gpp/chip/cost.c */
#elif defined(FIXED)
#include "data_q.h"
typedef int16_t num;
#define init_table()
#else
#include "data.h"
typedef float num;
void init_table(void);
#endif
#ifndef OWN_MAIN
void network(const num*,const num*,num*);void search(const num*,const num*,const num*,int,int,int,int,num*);int errors(const num*,const num*);
#endif
extern uint32_t _sidata,_sdata,_edata,_sbss,_ebss;int main(void);
#ifdef __riscv
#ifdef __riscv_flen
#define FCLR "fscsr x0\n"
#else
#define FCLR ""
#endif
extern char _stack;static char tls[256] __attribute__((aligned(16)));
#ifdef RTL
static void sh(int op,const void*a){if(op==4)for(const char*c=a;*c;c++)*(volatile uint32_t*)0x10000000=*c;else{*(volatile uint32_t*)0x10000004=1;for(;;);}}
#else
__attribute__((naked,noinline,aligned(16)))static void sh(int op,const void*a){__asm__(".option push\n.option norvc\nslli x0,x0,0x1f\nebreak\nsrai x0,x0,7\n.option pop\nret");}
#endif
static void fault(void){sh(4,"FAULT\n");sh(0x18,(void*)0x20023);for(;;);}
void cstart(void){for(uint32_t*s=&_sidata,*d=&_sdata;d<&_edata;)*d++=*s++;for(uint32_t*d=&_sbss;d<&_ebss;)*d++=0;main();sh(0x18,(void*)0x20026);for(;;);}
__attribute__((naked,section(".vec"),used))void _start(void){__asm__("la sp,_stack\nla tp,%0\nli t0,0x6000\ncsrs mstatus,t0\n" FCLR "la t0,%1\ncsrw mtvec,t0\nj cstart"::"i"(tls),"i"(fault));}
static uint32_t t0,c0,cy;static uint32_t ins(void){uint32_t x;__asm__ volatile("csrr %0,minstret":"=r"(x)::"memory");return x;}static uint32_t cyc(void){uint32_t x;__asm__ volatile("csrr %0,mcycle":"=r"(x)::"memory");return x;}
static void tic(void){t0=ins();c0=cyc();}static uint32_t toc(void){cy=cyc()-c0;return ins()-t0;}
#else
static void sh(int op,const void*a){register int r0 __asm__("r0")=op;register const void*r1 __asm__("r1")=a;__asm__ volatile("bkpt 0xAB"::"r"(r0),"r"(r1):"memory");}
#define ST ((volatile uint32_t*)0xE000E010)
void reset(void){*(volatile uint32_t*)0xE000ED88|=0xF<<20;__asm__ volatile("dsb\nisb");for(uint32_t*s=&_sidata,*d=&_sdata;d<&_edata;)*d++=*s++;for(uint32_t*d=&_sbss;d<&_ebss;)*d++=0;main();sh(0x18,(void*)0x20026);for(;;);}
static void fault(void){sh(4,"FAULT\n");sh(0x18,(void*)0x20023);for(;;);}
__attribute__((section(".vec"),used))const void*vec[16]={(void*)0x20400000,(void*)reset,(void*)fault,(void*)fault,(void*)fault,(void*)fault,(void*)fault};
static uint32_t t0,cy;static void tic(void){ST[1]=0xFFFFFF;ST[2]=0;ST[0]=5;t0=ST[2];}static uint32_t toc(void){return ((t0-ST[2])&0xFFFFFF)*40;}
#endif
#ifndef OWN_MAIN
int main(void){char b[120];num t[82];init_table();
#ifdef RTL
 __asm__ volatile("csrw 0x320,x0");                      /* start the counters */
#endif

 for(int f=0;f<NF;f++){tic();network(Z[f],S[f],t);uint32_t a=toc(),ka=cy;int ea=errors(t,S[f]);tic();search(Z[f],S[f],ST0[f],C0,t);uint32_t c=toc(),kc=cy;int ec=errors(t,S[f]);tic();search(Z[f],S[f],ST1[f],C1,t);uint32_t d=toc(),kd=cy;int ed=errors(t,S[f]);
  snprintf(b,sizeof b,"%d %lu %d %lu %d %lu %d %lu %lu %lu\n",f,(unsigned long)a,ea,(unsigned long)c,ec,(unsigned long)d,ed,(unsigned long)ka,(unsigned long)kc,(unsigned long)kd);sh(4,b);}return 0;}

#endif
