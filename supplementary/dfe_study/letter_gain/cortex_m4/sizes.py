"""Flash and RAM of the fixed-point receivers in bytes, from the object files of rx_q.c (one packet's worth of random starts for the 6976 search is counted). -> sizes.csv. Needs build_m4int_4/data_q.h."""
import subprocess, re; from pathlib import Path; import pandas as pd
HD = Path(__file__).resolve().parent; T = HD / 'build_size'; T.mkdir(exist_ok=True); rows = []
CH = {'Cortex-M4 (no FPU)': ('arm-none-eabi-', ['-mcpu=cortex-m4', '-mthumb', '-mfloat-abi=soft']), 'RV32IMC': ('riscv64-unknown-elf-', ['-march=rv32imc_zicsr', '-mabi=ilp32', '-msmall-data-limit=0', '--specs=picolibc.specs'])}
NET, SEA = {'network', 'gru', 'tab', 'Wih', 'Whh', 'bi', 'bh', 'wo'}, {'search', 'detect', 'fit', 'em', 'isqrt', 'W0', 'inv'}
for chip, (px, fl) in CH.items():
    for opt in ('-O3', '-Os'):
        o = T / 'rx.o'; subprocess.run([px + 'gcc', *fl, opt, '-ffunction-sections', '-fdata-sections', '-fstack-usage', f'-I{HD / "build_m4int_4"}', '-c', str(HD / 'rx_q.c'), '-o', str(o)], check=True)
        r = {'network': dict(code=0, tables=0, ram=0), 'search': dict(code=0, tables=192, ram=0)}
        for l in subprocess.run([px + 'nm', '-S', str(o)], capture_output=True, text=True).stdout.splitlines():
            f = l.split()
            if len(f) < 4: continue
            n, sz, t = f[3].split('.')[0], int(f[1], 16), f[2].lower(); w = 'network' if n in NET else 'search' if n in SEA or t == 'b' else 'skip'
            if w == 'skip' or n in ('Z', 'S', 'ST0', 'ST1'): continue
            sec = 'ram' if t == 'b' else 'tables' if t == 'r' else 'code'
            r[w][sec] += 1536 if n == 'a' else sz                       # 16 of the 24 reserved parameter sets are used: 16 x 96 bytes
        st = {m[0].split('.')[0]: int(m[1]) for m in re.findall(r':(\w+[\w.]*)\t(\d+)\t', (T / 'rx.su').read_text())}
        lib = subprocess.run([px + 'nm', '-u', str(o)], capture_output=True, text=True).stdout.split()
        for w, v in r.items(): v['stack'] = max(st.get(k, 0) for k in (NET if w == 'network' else {'search'})) + (max(st.get(k, 0) for k in ('detect', 'fit')) if w == 'search' else sum(st.get(k, 0) for k in ('gru',))*0); rows.append(dict(chip=chip, build=opt, receiver=w, **v, flash=v['code'] + v['tables'], library=' '.join(x for x in lib if x not in 'Uw') if w == 'search' else ''))
d = pd.DataFrame(rows); d.to_csv(HD / 'sizes.csv', index=False); print(d.to_string())
