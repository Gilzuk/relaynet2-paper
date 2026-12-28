"""python mem_chip.py network|linear F -> mem_chip_*.csv: complete runs of the final receiver with memory on the CV32E40P (-O3), two devices with 16 blocks each: decisions against the computer, cycles against the sum of the parts"""
import sys; A_ = sys.argv[1:]; sys.argv = ['x']; import pickle; from mem_full import *
o = pickle.load(open(f"{A_[1]}/train_{16 if A_[0] == 'network' else 0}_0.pkl", 'rb')); c = pd.read_csv(HD / f'mem_parts-O3_{A_[0]}.csv').cycles.to_numpy(); rows = []
for j, (k, fd) in enumerate((('EPA', 5), ('ETU', 1))):
    f = looplib('chip' + A_[0], o, o['T']) if j == 0 else f
    for t in range(99):                                                                              # the first device that uses its memory at least twice
        s = sequences(k, 1, 955200000 + 1000 * j + t, fd, 30); h = loop(s, f)[:16]
        if h[:, 4].sum() >= 2: break
    B, _ = full('-O3', o, o['T'], {q: v[:16] for q, v in s.items()}, False, f'{A_[0]}_memrun{j}'); m = c[0] + c[1] + c[8] + h[:, 6] * c[2] + h[:, 1] * (c[3] + c[4]) + h[:, 2] * c[5] + h[:, 3] * (c[6] + c[7]); print(A_[0], k, 'same decisions and results', np.array_equal(h[:, :4], B[:, 1:5]), 'attempts', h[:, 3].sum(), 'from memory', h[:, 4].sum(), 'cycles chip/parts %.4f' % (B[:, 5].sum() / m.sum()), flush=True); rows += [[k, *b, x] for b, x in zip(B, m)]
pd.DataFrame(rows, columns=['channel', 'block', 'correct', 'first_rounds', 'full_decodings', 'joint_attempts', 'cycles', 'cycles_from_parts']).to_csv(HD / f'mem_chip_{A_[0]}.csv', index=False, float_format='%.0f')
