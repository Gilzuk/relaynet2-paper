"""python parts.py -O3|-Os -> parts_O3.csv: cycles of simple stage (6 blocks), scaling of the reliabilities, decoder start, one decoder iteration, one joint attempt (6 blocks) on the CV32E40P; mean of 3 packets"""
import os; from rc import *; from rc import _a
def build(src, hdr, opt, tag, defs=()):
    O = HR / f'build{opt}_{tag}'; O.mkdir(exist_ok=True); (O / 'blocks.h').write_text(hdr); G = HR.parent.parent / 'cortex_m4'
    subprocess.run(['riscv64-unknown-elf-gcc', '-w', '-march=rv32imc_zicsr', '-mabi=ilp32', '-mcmodel=medany', '-msmall-data-limit=0', '--specs=picolibc.specs', '-DRTL', *defs, opt, '-ffunction-sections', '-fno-inline-functions-called-once', '-Wl,--gc-sections', '-nostartfiles', '-T', str(G / 'link_riscv.ld'), f'-I{O}', str(HR / src), '-o', str(O / 'f.elf')], check=True)
    subprocess.run(['riscv64-unknown-elf-objcopy', '-O', 'binary', str(O / 'f.elf'), str(O / 'f.bin')], check=True); b = (O / 'f.bin').read_bytes(); b += b'\0' * (-len(b) % 4); (O / 'f.hex').write_text('\n'.join(f'{v:08x}' for v in np.frombuffer(b, '<u4')))
    r = subprocess.run([os.environ['SIM'], f"+hex={O / 'f.hex'}", '+iwait=0'], capture_output=True, text=True, timeout=900); return [l.split() for l in (r.stderr + r.stdout).splitlines()]
if __name__ == '__main__':
    opt = _a[1]; D = [packets(k, 1, 900000 + i)[0] for i, k in enumerate(('TDL-A30', 'TDL-C300', 'robot0'))]; s = {k: np.concatenate([d[k] for d in D]) for k in 'YKNRC'}; r = build('parts.c', '#define NP_ 3\n' + tables() + arr('Y', 'int16_t', s['Y']) + arr('K', 'uint8_t', s['K']) + arr('N0', 'int32_t', s['N']) + arr('RN', 'int16_t', s['R'][:, 0]), opt, 'parts'); v = np.array([l for l in r if len(l) == 7 and l[0].isdigit()], int); print(opt, v.tolist())
    (HR / f'parts{opt}.csv').write_text('part,cycles\n' + ''.join(f'{n},{c:.6g}\n' for n, c in zip(('simple', 'scaling', 'decoder start', 'decoder iteration', 'joint attempt'), v[:, 2:].mean(0))))
