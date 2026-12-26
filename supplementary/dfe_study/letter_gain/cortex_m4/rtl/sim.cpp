#include "Vtb.h"
#include "verilated.h"
#include <cstdio>
#include <cstdlib>
int main(int c,char**v){Verilated::commandArgs(c,v);const char*m=Verilated::commandArgsPlusMatch("max=");long lim=*m?atol(m+5):3000000000L;Vtb t;t.rst_n=0;long n=0;
 for(;n<lim&&!t.done;n++){t.clk=0;t.eval();if(n==5)t.rst_n=1;t.clk=1;t.eval();}fflush(stdout);fprintf(stderr,"cycles %ld, last fetch %08x\n",n,(unsigned)t.pc);return t.done?0:1;}
