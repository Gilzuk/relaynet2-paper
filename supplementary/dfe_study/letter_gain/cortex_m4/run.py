"""Instructions per packet on an emulated Cortex-M4F, or RISC-V RV32IMAFC, for the receivers of pair.py, and a check that the C code decides like the original. python run.py SIR [riscv|riscvsoft] -> cortex_SIR.csv or riscv_SIR.csv; python run.py report [riscv|riscvsoft] -> cortex.csv or riscv.csv"""
import sys, subprocess; from pathlib import Path; HD = Path(__file__).resolve().parent; sys.path.insert(0, str(HD.parent)); A = sys.argv[1]; NAME = sys.argv[2] if len(sys.argv) > 2 else 'cortex'; RV = NAME != 'cortex';  # riscv: with floating-point unit; riscvsoft: without sys.argv[1:] = ['x']
import numpy as np, pandas as pd
NF = 40
if A != 'report':
    import pair, fair, torch, gru; sir = int(A); B = HD / f'build_{NAME}_{A}'; B.mkdir(exist_ok=True); W0 = fair.prior(); (lo, l0), (hi, l1) = pair.best(860, sir), pair.best(6976, sir); assert l0 == l1; d = np.load(HD.parent / f'pair_{sir}.npz'); n = gru.load(HD.parent / 'gru/h10_s1.pt'); p = {k: v.numpy() for k, v in n.state_dict().items()}
    def a(x): x = np.asarray(x); return '{' + ','.join(a(v) if x.ndim > 1 else f'{float(v):.9g}f' if 'e' in f'{float(v):.9g}' or '.' in f'{float(v):.9g}' else f'{float(v):.9g}.f' for v in x) + '}'
    def starts(c, j):
        r = []
        for b in range(NF): g = np.random.default_rng([b, j]); q = np.array([g.normal(size=(3, 2)) for _ in range(c[0])]); r.append((q / np.linalg.norm(q, axis=(1, 2))[:, None, None]).ravel())
        return np.array(r)
    P = lambda k: np.stack([p[f'rnn.{k}_l0'], p[f'rnn.{k}_l0_reverse']]); st = (starts(lo, 0), starts(hi, 1)); g = lambda t, nm, x: f'static const {t} {nm}' + ''.join(f'[{i}]' for i in np.shape(x)) + f'={a(x)};\n'
    (B / 'data.h').write_text(f'#pragma GCC diagnostic ignored "-Wunused-variable"\n#define NF {NF}\n#define LAM {float(l0)}f\n#define C0 {",".join(map(str, lo))}\n#define C1 {",".join(map(str, hi))}\nstatic const float bo={float(p["out.bias"][0]):.9g}f;\n' + g('float', 'Wih', P('weight_ih')) + g('float', 'Whh', P('weight_hh')) + g('float', 'bi', P('bias_ih')) + g('float', 'bh', P('bias_hh')) + g('float', 'wo', p['out.weight'][0]) + g('float', 'W0', W0) + g('float', 'Z', d['z'][:NF].reshape(NF, -1)) + g('float', 'S', d['s'][:NF].astype(float)) + g('float', 'ST0', st[0]) + g('float', 'ST1', st[1]))
    CC = ['riscv64-unknown-elf-gcc', *(['-march=rv32imafc_zicsr', '-mabi=ilp32f'] if NAME == 'riscv' else ['-march=rv32imac_zicsr', '-mabi=ilp32']), '-mcmodel=medany', '-msmall-data-limit=0', '--specs=picolibc.specs'] if RV else ['arm-none-eabi-gcc', '-mcpu=cortex-m4', '-mthumb', '-mfpu=fpv4-sp-d16', '-mfloat-abi=hard', '--specs=nano.specs', '--specs=nosys.specs']
    subprocess.run([*CC, '-O3', '-ffast-math', '-fsingle-precision-constant', '-ffunction-sections', '-Wl,--gc-sections', '-nostartfiles', '-T', str(HD / ('link_riscv.ld' if RV else 'link.ld')), f'-I{B}', str(HD / 'rx.c'), str(HD / 'main.c'), '-lm', '-o', str(B / 'rx.elf')], check=True)
    o = subprocess.run([*(['qemu-system-riscv32', '-M', 'virt', '-bios', 'none'] if RV else ['qemu-system-arm', '-M', 'mps2-an386']), '-nographic', '-monitor', 'none', '-serial', 'none', '-semihosting-config', 'enable=on,target=native', '-icount', 'shift=0', '-kernel', str(B / 'rx.elf')], capture_output=True, text=True, timeout=100); r = np.array([l.split() for l in (o.stderr + o.stdout).splitlines() if l and l[0].isdigit()], int)
    ref = np.stack([gru.errors(n, torch.tensor(d['z'][:NF]), torch.tensor(d['s'][:NF], dtype=torch.float32)).numpy(), d['e'][:NF, 0], d['e'][:NF, 1]], 1)
    x = pd.DataFrame(np.c_[r, ref], columns='frame ins_network err_network ins_small err_small ins_large err_large ref_network ref_small ref_large'.split()); x.to_csv(HD / f'{NAME}_{sir}.csv', index=False); print(sir, len(x), {k: (int(x[f'ins_{k}'].mean()), f"{(x[f'err_{k}'] == x[f'ref_{k}']).sum()}/{NF} same errors") for k in ('network', 'small', 'large')})
else:
    q = pd.read_csv(HD.parent / 'pair.csv'); rows = []
    for sir in (4, 6, 8, 10, 12):
        x = pd.read_csv(HD / f'{NAME}_{sir}.csv').mean(); f = q[q.sir == sir].set_index('receiver'); s = lambda k: (f.mults[k] - 860) / 6976
        for k, v in (('network alone', x.ins_network), ('pair', x.ins_network + s('pair') * x.ins_large), ('classical pair', x.ins_small + s('classical pair') * x.ins_large), ('trellis 6976', x.ins_large), ('trellis 860', x.ins_small)): rows.append(dict(sir=sir, receiver=k, instructions=v, share=v / x.ins_large, packets0=f.packets0[k] if k in f.index else np.nan))
    d = pd.DataFrame(rows); d.to_csv(HD / f'{NAME}.csv', index=False, float_format='%.6g'); print(d.round(4).to_string())
