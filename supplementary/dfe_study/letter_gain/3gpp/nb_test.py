"""NB-IoT downlink, confirmation; see ../PROTOCOL.md, part "3GPP". python nb_test.py SNR [blocks] -> nb_SNR.csv"""
import sys; A_ = sys.argv[1:]; from nb_explore import *; import pandas as pd; from pathlib import Path; Path_ = Path(__file__).parent
SET, TRIES = (4, 4, 24, 1, 1), 4; BIG = (8, 4, 24, 1, 2)
if __name__ == '__main__':
    torch.set_num_threads(1); snr = float(A_[0]); N_ = int(A_[1]) if len(A_) > 1 else 10000; n0 = 10 ** (-snr / 10); rows = []; t0 = time.time()
    for sir in (0, 5, 10):
        P = []
        for part in range(N_ // 1000):
            g = torch.Generator().manual_seed(780000000 + 1000 * sir + part + int(snr) * 100000); c, x, y, b = blocks(1000, snr, sir, g); s, ps = good(simple(y, x)[0], c); ok, done, wrong = s.clone(), ps.clone(), ps & ~s; cost_, dec = torch.full((1000,), 4.), torch.ones(1000)
            for k in range(TRIES):                        # new random starts for every block whose CRC still fails
                i = torch.nonzero(~done)[:, 0]
                if len(i) == 0: break
                r, p = good(joint(y[i], x[i], n0, known=joint2(y[i], x[i], n0, *SET, g)), c[i]); cost_[i] += cost(*SET); dec[i] += 1; ok[i], done[i], wrong[i] = r & p, p, p & ~r
                if k == 0: ok1, c1, d1 = ok.clone(), cost_.clone(), dec.clone()
            j, _ = good(joint(y, x, n0, known=joint2(y, x, n0, *BIG, g)), c); h = torch.stack([torch.linalg.lstsq(torch.stack([Q[x[i]], Q[b[i]]], 1), y[i]).solution for i in range(1000)]); t, _ = good(joint(y, x, n0, known=(h[:, :1], h[:, 1:])), c); P.append(torch.stack([v.float() for v in (s, j, ok1, ok, t, c1, cost_, d1, dec, wrong)], 1))
        P = torch.cat(P).numpy(); m = P.mean(0); ci = lambda d: 1.96 * d.std() / len(d) ** .5
        for nm, i, co, de in (('simple', 0, 4., 1.), ('joint', 1, cost(*BIG), 1.), ('simple, joint once', 2, m[5], m[7]), ('simple, joint until CRC passes', 3, m[6], m[8]), ('told both channels', 4, 32., 1.)): rows.append(dict(snr=snr, sir=sir, receiver=nm, blocks0=m[i], mults=co, decodings=de, gain_joint=m[i] - m[1], half=ci(P[:, i] - P[:, 1]), wrong=int(P[:, 9].sum()) if i == 3 else 0, n=len(P)))
        print(pd.DataFrame(rows[-5:]).round(4).to_string(header=sir == 0, index=False), round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(Path_ / f'nb_{int(snr)}.csv', index=False, float_format='%.6g')
