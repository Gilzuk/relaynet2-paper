"""How nonlinear is the hard decision of the two-unit receiver NN2 in the coded tests?

With odd units, no biases and a linear output, sign(v1 tanh r1 + v2 tanh r2) equals
sign(r1 + r2), up to the common sign of v, whenever v1 = v2: NN2 then decides like a linear
DFE. This script reruns archived trials of NN2 with soft Viterbi at both nodes and
 (1) counts the payload symbols at which NN2 and the linear rule v1 r1 + v2 r2 with the same
     state disagree (a read-only diagnostic);
 (2) runs a linear twin, NN2 with the tanh removed and nothing else changed.
Destination error counts of NN2 are checked block by block against the archive
(codedgrid_slow.npz for gradual Echo64 with 358 inputs; factory_46.csv, trials 200-399, for
the halls with 46 inputs at 14 dB). Exploratory; added in review, not prespecified.
Run after `bash reproduce.sh build`:

    python nn2_linearity.py          # writes nn2_linearity.csv
"""
import csv
import subprocess
from factory_link import c, np, s, pd, pair
ct, I, C, D = c.ct, c.I, c.C, c.D


def chain(H, N, a, info, pil, fill, short, act):
    lib = ct.CDLL('./libprobe.so').probe2
    lib.argtypes = [I, I, I, C, D, D, D, D]
    lib.restype = None
    sl = slice(c.P, c.P + 404 * c.frames)
    row, bits = [], info
    for h, noise in zip(H, N):
        t = c.source(bits, pil, fill)
        p = np.r_[t[:c.P], np.zeros(len(t) - c.P)]
        y = c.forward(t, h, noise * a)
        d, q, lin = (np.empty(len(y)) for _ in range(3))
        lib(len(y), short, act, y, p, d, q, lin)
        e = np.where(lin[sl] >= 0, 1, -1)
        row += [(d[sl] != e).sum(), (d[sl] != t[sl]).sum()]
        q[c.P - 1] = p[c.P - 1]
        z = (q[sl] * q[c.P - 1:sl.stop - 1]).reshape(c.frames, -1)[:, c.inv]
        bits = c.decode_data(z, 'soft')
    return row + [(bits != info).sum()]


def trial(job):
    kind, b, snr = job[:3]
    if kind == 'Echo64':
        x, H, N = c.inputs('Echo64', 10, 70, b)
    else:
        H = pair(b, *job[3:])[:2]
        g = np.random.default_rng([732414, b])
        x = g.choice([-1., 1.], 20000)
        N = [(g.normal(size=m) + 1j * g.normal(size=m)) / np.sqrt(2) for m in (20000, 19995)]
    info = np.random.default_rng([77010, b]).choice([-1., 1.], (c.frames, 200))
    args = (H, N, 10 ** (-snr / 20), info, x[:c.P], x[c.P + 404 * c.frames:], int(kind != 'Echo64'))
    return chain(*args, 1) + chain(*args, 0)


if __name__ == '__main__':
    subprocess.run('g++ -O3 -ffast-math -march=native -fPIC -shared nn2_linearity.cpp -o libprobe.so'.split(), check=True)
    echo = np.load('codedgrid_slow.npz')
    hall = pd.read_csv('factory_46.csv')
    out, m = [], 200 * 404 * c.frames
    with s.Pool(4) as pool:
        def run(label, jobs, ref, dfe):
            z = np.array(pool.map(trial, jobs, chunksize=2), float)
            t = z.sum(0).astype(int)
            w = np.random.default_rng(90210).multinomial(200, np.full(200, 1 / 200), 10000)
            ci = np.quantile(w @ (z[:, 9] - z[:, 4]) / 200 / 7600, [.025, .975])
            out.append([*label, m, t[0], t[2], t[1], t[3], int(dfe.sum()), int(ref.sum()), t[4],
                        int((z[:, 4] == ref).sum()), t[9], *ci,
                        *(int((v <= 7.6).sum()) for v in (dfe, z[:, 4], z[:, 9]))])
            print(*out[-1], flush=True)
        for n in range(10, 16):
            a = echo['counts'][list(echo['snrs']).index(n), :, :, 1].astype(int)
            run(['Echo64', 358, 70, n], [('Echo64', b, n) for b in range(200)], a[:, 1], a[:, 0])
        for L, B in [(120, 60), (300, 150)]:
            for hz in (5, 20, 70):
                f = hall[(hall.length == L) & (hall.hz == hz) & (hall.db == 14) & (hall.trial >= 200)]
                get = lambda k: f[f.method == k].sort_values('trial').dest_errors.to_numpy()
                run([f'{L}x{B} m', 46, hz, 14], [('hall', b, 14, L, B, hz) for b in range(200, 400)],
                    get('NN2soft'), get('DFE'))
    with open('nn2_linearity.csv', 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow('channel inputs doppler_hz snr_dB payload_symbols_per_node disagree_relay disagree_dest '
                   'nn2_symbol_errors_relay nn2_symbol_errors_dest dfe_info_errors archived_nn2_info_errors '
                   'nn2_info_errors blocks_identical_to_archive twin_info_errors twin_minus_nn2_ber_lo '
                   'twin_minus_nn2_ber_hi dfe_pass nn2_pass twin_pass'.split())
        w.writerows(out)
