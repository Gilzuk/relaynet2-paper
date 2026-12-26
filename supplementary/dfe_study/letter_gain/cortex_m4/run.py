"""Instructions (QEMU) or clock cycles (hardware design of the CV32E40P core) per packet, and a check that the C code decides as it does on the host.
python run.py SIR TARGET -> TARGET_SIR.csv; python run.py report TARGET -> TARGET.csv
Floating point: cortex (Cortex-M4F), riscv (RV32IMAFC), riscvsoft (RV32IMAC, software floating point). Fixed point, no floating-point unit: m4int (Cortex-M4), rv32int (RV32IMC), cv32int (CV32E40P, RV32IMC, clock cycles),
cv32wait (the same with one wait state of the instruction memory). For the last two SIM is the simulator made by rtl/build.sh.
TARGET_os: compiled for size (-Os) instead of speed (-O3). TARGET_table, TARGET_table_os: the trellis with table metrics (22 instead of 128 multiplications per sample)."""
import sys, os, subprocess; from pathlib import Path; HD = Path(__file__).resolve().parent; sys.path.insert(0, str(HD.parent)); A, NAME = sys.argv[1], sys.argv[2]; sys.argv[1:] = ['x']; FULL = NAME; NAME = NAME.removesuffix('_os'); TAB = NAME.endswith('_table'); NAME = NAME.removesuffix('_table'); OPT = '-Os' if FULL.endswith('_os') else '-O3'
import numpy as np, pandas as pd
FIX, RTL, ARM = NAME in ('m4int', 'rv32int', 'cv32int', 'cv32wait'), NAME.startswith('cv32'), NAME in ('cortex', 'm4int'); NF = 2 if RTL else 40
ISA = dict(cortex=['-mfpu=fpv4-sp-d16', '-mfloat-abi=hard'], m4int=['-mfloat-abi=soft'], riscv=['-march=rv32imafc_zicsr', '-mabi=ilp32f'], riscvsoft=['-march=rv32imac_zicsr', '-mabi=ilp32']).get(NAME, ['-march=rv32imc_zicsr', '-mabi=ilp32'])
if A != 'report':
    import pair, fair, torch, gru, fixed; sir = int(A); B = HD / f'build_{FULL}_{A}'; B.mkdir(exist_ok=True); W0 = fair.prior(); (lo, l0), (hi, l1) = pair.best(860, sir), pair.best(6976, sir); assert l0 == l1; d = np.load(HD.parent / f'pair_{sir}.npz'); f1 = HD.parent / 'gru/h10_s1.pt'; n = gru.load(f1); p = {k: v.numpy() for k, v in n.state_dict().items()}
    if FIX: (B / 'data_q.h').write_text(fixed.header(f1, W0, l0, (d['s'][:NF], d['z'][:NF]), [np.array([fixed.starts(b, j, c[0]) for b in range(NF)]) for j, c in enumerate((lo, hi))], (lo, hi))[0])
    else:
        fl = lambda v: f'{float(v):.9g}' + ('f' if set('e.') & set(f'{float(v):.9g}') else '.f')
        def a(x): x = np.asarray(x); return '{' + ','.join(a(v) if x.ndim > 1 else fl(v) for v in x) + '}'
        def starts(c, j):
            r = []
            for b in range(NF): g = np.random.default_rng([b, j]); q = np.array([g.normal(size=(3, 2)) for _ in range(c[0])]); r.append((q / np.linalg.norm(q, axis=(1, 2))[:, None, None]).ravel())
            return np.array(r)
        P = lambda k: np.stack([p[f'rnn.{k}_l0'], p[f'rnn.{k}_l0_reverse']]); g = lambda t, nm, x: f'static const {t} {nm}' + ''.join(f'[{i}]' for i in np.shape(x)) + f'={a(x)};\n'
        (B / 'data.h').write_text(f'#pragma GCC diagnostic ignored "-Wunused-variable"\n#define NF {NF}\n#define LAM {float(l0)}f\n#define C0 {",".join(map(str, lo))}\n#define C1 {",".join(map(str, hi))}\nstatic const float bo={float(p["out.bias"][0]):.9g}f;\n' + ''.join(g('float', *v) for v in (('Wih', P('weight_ih')), ('Whh', P('weight_hh')), ('bi', P('bias_ih')), ('bh', P('bias_hh')), ('wo', p['out.weight'][0]), ('W0', W0), ('Z', d['z'][:NF].reshape(NF, -1)), ('S', d['s'][:NF].astype(float)), ('ST0', starts(lo, 0)), ('ST1', starts(hi, 1)))))
    CC = ['arm-none-eabi-gcc', '-mcpu=cortex-m4', '-mthumb', *ISA, '--specs=nano.specs', '--specs=nosys.specs'] if ARM else ['riscv64-unknown-elf-gcc', *ISA, '-mcmodel=medany', '-msmall-data-limit=0', '--specs=picolibc.specs']
    subprocess.run([*CC, *(['-DRTL'] if RTL else []), *(['-DFIXED'] if FIX else []), *(['-DTABLE'] if TAB else []), OPT, '-ffast-math', '-fsingle-precision-constant', '-ffunction-sections', '-Wl,--gc-sections', '-nostartfiles', '-T', str(HD / ('link.ld' if ARM else 'link_riscv.ld')), f'-I{B}', str(HD / ('rx_q.c' if FIX else 'rx.c')), str(HD / 'main.c'), '-lm', '-o', str(B / 'rx.elf')], check=True, stderr=None if 'V' in os.environ else subprocess.DEVNULL)
    if RTL:
        subprocess.run(['riscv64-unknown-elf-objcopy', '-O', 'binary', str(B / 'rx.elf'), str(B / 'rx.bin')], check=True); x = (B / 'rx.bin').read_bytes(); x += b'\0' * (-len(x) % 4); (B / 'rx.hex').write_text('\n'.join(f'{v:08x}' for v in np.frombuffer(x, '<u4')))
        cmd = [os.environ['SIM'], f"+hex={B / 'rx.hex'}", f"+iwait={int(NAME == 'cv32wait')}"]
    else: cmd = [*(['qemu-system-arm', '-M', 'mps2-an386'] if ARM else ['qemu-system-riscv32', '-M', 'virt', '-bios', 'none']), '-nographic', '-monitor', 'none', '-serial', 'none', '-semihosting-config', 'enable=on,target=native', '-icount', 'shift=0', '-kernel', str(B / 'rx.elf')]
    o = subprocess.run(cmd, capture_output=True, text=True, timeout=900); r = np.array([l.split() for l in (o.stderr + o.stdout).splitlines() if l and l[0].isdigit()], int)
    ref = np.load(HD / f'fixed_{sir}.npz')['e'][:NF][:, [0, 10, 11]] if FIX else np.stack([gru.errors(n, torch.tensor(d['z'][:NF]), torch.tensor(d['s'][:NF], dtype=torch.float32)).numpy(), d['e'][:NF, 0], d['e'][:NF, 1]], 1)
    x = pd.DataFrame(np.c_[r, ref], columns='frame ins_network err_network ins_small err_small ins_large err_large cyc_network cyc_small cyc_large ref_network ref_small ref_large'.split())
    if not RTL: x = x.drop(columns=['cyc_network', 'cyc_small', 'cyc_large'])
    x.to_csv(HD / f'{FULL}_{sir}.csv', index=False); print(FULL, sir, len(x), {k: (int(x[f'ins_{k}'].mean()), *([int(x[f'cyc_{k}'].mean())] if RTL else []), f"{(x[f'err_{k}'] == x[f'ref_{k}']).sum()}/{NF}") for k in ('network', 'small', 'large')}, flush=True)
else:
    q = pd.read_csv(HD.parent / 'pair.csv'); rows = []
    for sir in (4, 6, 8, 10, 12):
        if not (HD / f'{FULL}_{sir}.csv').exists(): continue
        x = pd.read_csv(HD / f'{FULL}_{sir}.csv').mean(); c = [x[('cyc_' if RTL else 'ins_') + k] for k in ('network', 'small', 'large')]
        if FIX: e = np.load(HD / f'fixed_{sir}.npz')['e'].astype(int); N, L, G = e[:, :10], e[:, 10:11], e[:, 11:]; sh = {'pair': (N > 0).mean(), 'classical pair': (L > 0).mean()}; ok = {'network alone': (N == 0).mean(), 'pair': ((N == 0) | (G == 0)).mean(), 'classical pair': ((L == 0) | (G == 0)).mean(), 'trellis 6976': (G == 0).mean(), 'trellis 860': (L == 0).mean()}
        else: f = q[q.sir == sir].set_index('receiver'); sh = {k: (f.mults[k] - 860) / 6976 for k in ('pair', 'classical pair')}; ok = f.packets0.to_dict()
        for k, v in (('network alone', c[0]), ('pair', c[0] + sh['pair'] * c[2]), ('classical pair', c[1] + sh['classical pair'] * c[2]), ('trellis 6976', c[2]), ('trellis 860', c[1])): rows.append({'sir': sir, 'receiver': k, 'cycles' if RTL else 'instructions': v, 'share': v / c[2], 'packets0': ok.get(k, np.nan)})
    d = pd.DataFrame(rows); d.to_csv(HD / f'{FULL}.csv', index=False, float_format='%.6g'); print(d.round(4).to_string())
