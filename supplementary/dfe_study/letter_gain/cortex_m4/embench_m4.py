"""Cycles per instruction of a real Cortex-M4 on integer programs: published Embench-IoT times (STM32F4 at 16 MHz, no floating-point unit, -O2) divided by the instructions counted in QEMU with the same flags. -> embench_m4.csv
python embench_m4.py DIR; DIR: checkout of https://github.com/embench/embench-iot at 09c2ed8c3b7008c95d08b038de4a3f6dc103ed70. The compiler here is GCC 13.2 with newlib-nano, there GCC 14.1 with newlib."""
import sys, json, subprocess, glob; from pathlib import Path; import pandas as pd
D, HD = Path(sys.argv[1]), Path(__file__).resolve().parent; B = HD / 'build_embench'; B.mkdir(exist_ok=True); base = json.loads((D / 'baseline-data/speed.json').read_text()); rows = []
m = (HD / 'main.c').read_text(); a, b = m.index('extern uint32_t _sidata'), m.index('int main(void){char'); i = m.index('#ifdef __riscv\n'); j = m.index('#else\nstatic void sh(int op,const void*a){register')
(B / 'h.c').write_text('#include <stdio.h>\n#include <stdint.h>\n' + m[a:i] + m[j + 6:m.index('#endif\n', j)] + '''
void initialise_benchmark(void);void warm_caches(int);int benchmark(void);int verify_benchmark(int);
int main(void){char b[60];initialise_benchmark();warm_caches(1);tic();volatile int r=benchmark();uint32_t n=toc();snprintf(b,60,"%lu %d\\n",(unsigned long)n,verify_benchmark(r));sh(4,b);return 0;}''')
for n in base:
    src = glob.glob(str(D / f'src/{n}/*.c')); c = subprocess.run(['arm-none-eabi-gcc', '-O2', '-mcpu=cortex-m4', '-mthumb', '-mfloat-abi=soft', '-ffunction-sections', '-fdata-sections', '-DGLOBAL_SCALE_FACTOR=1', '-DWARMUP_HEAT=1', '-Wl,--gc-sections', '-nostartfiles', '--specs=nano.specs', '--specs=nosys.specs', '-T', str(HD / 'link.ld'), f'-I{D}/support', *src, str(D / 'support/beebsc.c'), str(B / 'h.c'), '-lm', '-o', str(B / 'b.elf')], capture_output=True, text=True)
    if c.returncode: print(n, 'does not build', c.stderr[-150:]); continue
    o = subprocess.run(['qemu-system-arm', '-M', 'mps2-an386', '-nographic', '-monitor', 'none', '-serial', 'none', '-semihosting-config', 'enable=on,target=native', '-icount', 'shift=0', '-kernel', str(B / 'b.elf')], capture_output=True, text=True, timeout=60); v = (o.stderr + o.stdout).split()
    if len(v) != 2: print(n, 'failed', v[:4]); continue
    rows.append(dict(program=n, published_ms=base[n], instructions_per_MHz=int(v[0]), correct=int(v[1]), cycles_per_instruction=base[n] * 1000 / int(v[0])))
d = pd.DataFrame(rows); d.to_csv(HD / 'embench_m4.csv', index=False, float_format='%.5g'); print(d.round(3).to_string()); print(d.cycles_per_instruction.describe().round(2).to_string())
