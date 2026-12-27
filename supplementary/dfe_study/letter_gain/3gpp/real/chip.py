"""The receivers with offset correction (recv.py) on the clock-by-clock simulated CV32E40P; environment SIM: the simulator (../../cortex_m4/rtl/build.sh).
python chip.py parts nb|rc -> parts_nb.csv, parts_rc.csv (network and linear rule, -O3); python chip.py full nb|rc FOLDER N SEEDSHIFT -> complete runs with the selectors of FOLDER, against this computer"""
import sys; AV = sys.argv[1:]; from gen import *; import recv, os, pickle, pandas as pd, rx_sel, rc_sel; from joint_check import arr, q_
LO = -2 ** 31; TRN = dict(nb=('EPA', 'ETU', 'robot0'), rc=('TDL-A30', 'TDL-C300', 'robot0'))
def build(w, src, hdr, tag, defs=(), old=False):
    O = HM / f'build/{tag}'; O.mkdir(parents=True, exist_ok=True); lib(w); G = T3.parent / 'cortex_m4'
    for a, b in (('joint_off.h', 'joint_off.h'), (f'{w}_off.h', 'rx.h' if w == 'nb' else 'rc.h')): (O / b).write_text((HM / 'build' / a).read_text())
    if old: (O / 'joint_off.h').write_text((T3 / 'chip/joint.h').read_text() + '\nstatic int16_t OR_[NEL][2];\n')
    c = (T3 / ('chip' if w == 'nb' else 'redcap') / src).read_text().replace('"../../cortex_m4/main.c"', f'"{G}/main.c"').replace('"../rc.h"', '"rc.h"').replace('"../sel.h"', f'"{T3}/redcap/sel.h"').replace('#include "../chip/', f'#include "{T3}/chip/')
    L = 'for(int q=0;q<NEL;q++)for(int f=0;f<2;f++)OR_[q][f]=ORT[%s][q][f];'; m = [('{int p[4]={0};uint32_t c=cyc();', 'b'), ('{int p[3]={0};uint32_t c=cyc();', 'a'), ('{i32 f[3];uint32_t c=cyc(),t[5];', 'a')]; k = 0
    for a, i in m:
        if a in c: c = c.replace(a, '{' + L % i + a[1:]); k += 1
    assert k == 1; (O / 'm.c').write_text(c); (O / 'blocks.h').write_text(hdr)
    subprocess.run(['riscv64-unknown-elf-gcc', '-w', '-march=rv32imc_zicsr', '-mabi=ilp32', '-mcmodel=medany', '-msmall-data-limit=0', '--specs=picolibc.specs', '-DRTL', *defs, '-O3', '-ffunction-sections', '-fno-inline-functions-called-once', '-Wl,--gc-sections', '-nostartfiles', '-T', str(G / 'link_riscv.ld'), f'-I{O}', str(O / 'm.c'), '-o', str(O / 'f.elf')], check=True)
    subprocess.run(['riscv64-unknown-elf-objcopy', '-O', 'binary', str(O / 'f.elf'), str(O / 'f.bin')], check=True); b = (O / 'f.bin').read_bytes(); b += b'\0' * (-len(b) % 4); (O / 'f.hex').write_text('\n'.join(f'{v:08x}' for v in np.frombuffer(b, '<u4')))
    r = subprocess.run([os.environ['SIM'], f"+hex={O / 'f.hex'}", '+iwait=0'], capture_output=True, text=True, timeout=900); return [l.split() for l in (r.stderr + r.stdout).splitlines()]
def signals(w, n, base):
    f = lib(w); D = [run(w, c, base + i, n, 'real', f, True) for i, c in enumerate(TRN[w])]; s = {k: np.concatenate([d[3][k] for d in D]) for k in 'YKNRC'}; s['ORT'] = np.concatenate([rotation(w, *d[3]['OR']) for d in D]); return np.concatenate([d[0] for d in D]), s
def header(w, s, o, t):
    n = len(s['Y']); H = max(o['H'], 1); sel = arr('W1', 'int16_t', o['W1']) + arr('B1', 'int32_t', o['B1']) + arr('W2', 'int16_t', o['W2']) + arr('B2', 'int32_t', o['B2']) + arr('TH', 'int32_t', [max(int(v), LO + 1) for v in t]); ot = arr('ORT', 'int16_t', s['ORT']) + f'#define HID {H}\n#define TANH {int(o["H"] > 0)}\n'
    if w == 'nb': return f'#define NB {n}\n#define SELECTOR\n' + ot + rx.tables2() + arr('Y', 'int16_t', s['Y']) + arr('XK', 'uint8_t', s['K']) + arr('N0', 'int32_t', s['N']) + arr('RN', 'int16_t', s['R']) + arr('BITS', 'uint8_t', s['C']) + sel + arr('TAB', 'int16_t', q_(np.tanh(np.arange(130) / 32), 4096))
    return f'#define NP_ {n}\n#define CK {rc_sel.CK}\n' + ot + rc.tables() + arr('Y', 'int16_t', s['Y']) + arr('K', 'uint8_t', s['K']) + arr('N0', 'int32_t', s['N']) + arr('RN', 'int16_t', s['R'][:, 0]) + arr('BITS', 'uint8_t', s['C']) + sel + arr('TAB', 'int16_t', rc_sel.TAB)
if __name__ == '__main__':
    import json; w = AV[1]; old = [{k: v if k == 'H' else np.array(v, np.int64) for k, v in s.items()} for s in json.load(open(T3 / 'gpu/selectors.json'))[w]]
    if AV[0] == 'parts':
        o_, s = signals(w, 6 if w == 'nb' else 4, 1109000000)
        if w == 'nb':
            R = {}
            for name, o in (('network', old[0]), ('linear', old[-1])): L = build(w, 'full.c', header(w, s, o, [LO] * 6), f'nb_parts_{name}', ['-DPARTS']); P = np.array([l[1:] for l in L if l and l[0] == 'P'], float); R[name] = (P[:, 1] / np.maximum(P[:, 2], 1))[:8]
            d = pd.DataFrame(R, index=['simple', 'features 1', 'one judgement', 'round 1', 'peek', 'rounds 2 and 3', 'joint attempt', 'features 2']).rename_axis('part')
        else: L = build(w, 'parts.c', header(w, s, old[0], [0] * 5), 'rc_parts'); v = np.array([l for l in L if len(l) == 7 and l[0].isdigit()], int); d = pd.DataFrame(dict(cycles=v[:, 2:].mean(0)), index=['simple', 'scaling', 'decoder start', 'decoder iteration', 'joint attempt']).rename_axis('part')
        L = build(w, 'full.c' if w == 'nb' else 'parts.c', header(w, s, old[-1], [LO] * (6 if w == 'nb' else 5)), f'{w}_parts_old', ['-DPARTS'] if w == 'nb' else [], True); print('joint attempt without the correction, same blocks:', [float(l[2]) / float(l[3]) for l in L if l and l[:2] == ['P', '6']] if w == 'nb' else np.mean([float(l[6]) for l in L if len(l) == 7 and l[0].isdigit()]))
        d.to_csv(HM / f'parts_{w}.csv', float_format='%.6g'); print(d)
    if AV[0] == 'full':
        F, n, sh = AV[2], int(AV[3]), int(AV[4]); o = pickle.load(open(f'{F}/sel_{w}_16_0.pkl', 'rb')); t = o['T'][o['main']]; h, s = signals(w, n, 1208000000 + sh); R = rx_sel if w == 'nb' else rc_sel; from decide import data, run_closed; d = data(w, h); r = run_closed(R.scores(o, d), d['ok'], t, d['closed']) if w == 'nb' else R.run(R.scores(o, d), d, t); L = build(w, 'full.c', header(w, s, o, t), f'{w}_full{sh}'); B = np.array([l for l in L if len(l) == 6 and l[0].isdigit()], int)
        from costs import cost; m = R.cycles(r, cost(w, 16), 1); a = np.stack([np.asarray(v).astype(int) for v in r[:4]], 1); print(w, len(B), 'blocks; same decisions and results:', np.array_equal(a, B[:, 1:5]), 'cycles chip/parts', B[:, 5].sum() / m.sum()); pd.DataFrame(np.c_[B[:, 1:], m], columns=['correct', 'a', 'b', 'c', 'cycles', 'cycles_from_parts']).to_csv(HM / f'full_{w}_{sh}.csv', index=False, float_format='%.0f')
