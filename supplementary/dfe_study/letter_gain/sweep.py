"""SNR sweep 0 to 20 dB at SIR 8 dB, 13 known and 64 payload symbols. Usage: python sweep.py -> sweep_tuning.csv, sweep.csv
Network and classical priors trained on SNR -2 to 24 dB, SIR 4 to 14 dB. Classical settings chosen per SNR on 600 tuning frames,
then 3000 fresh frames for all receivers; five trained networks. Everything else as in PROTOCOL.md."""
import sys; sys.argv[1:] = ['dev']
import explore6 as G
from explore6 import *
def data(seed, frames=8000, n=150):
    g = np.random.default_rng(seed); X, Y, Z, C, U = [], [], [], [], []; b = n - 5
    for _ in range(frames):
        s, y, _ = link(g, n, g.uniform(-2, 24), g.uniform(4, 14), 1); z = rot(y); z = z if z[:, 0] @ s >= 0 else -z; X.append(feats2(z, s, A0, b, F)); Y.append(s[A0:b]); Z.append(z[A0:b]); C.append(cells(s, A0, b, *TC)); U.append(win(z[:, 1], A0, b))
    return np.ascontiguousarray(np.concatenate(X)), np.concatenate(Y), np.concatenate(Z), np.concatenate(C), np.concatenate(U)
G.data = data; G.PAY = (64,); G.B0 = 96000000; SNR = range(0, 21, 2)
if __name__ == '__main__':
    t0 = time.time(); J = [(r, 32) for r in range(5)] + [(0, 0)]
    with Pool(4) as p: f = dict(zip(J, p.map(G.fit6, J, chunksize=1)))
    G.LIN = f.pop((0, 0)); nets = f; G.NET = {}; G.PICK = {}; tune = []; rows = []; print('fits', time.time() - t0, flush=True); g = np.random.default_rng(18); wb = g.multinomial(3000, np.full(3000, 1 / 3000), 4000) / 3000; wr = g.multinomial(5, np.full(5, .2), 4000) / 5
    for snr in SNR:
        G.CONF = False; G.NET = {}
        with Pool(4) as p: d = pd.DataFrame(p.map(test6, [((snr, 8), b) for b in range(600)], chunksize=5)).mean()
        tune += [dict(snr=snr, receiver=k[1], setting=str(k[2]), ber=x) for k, x in d.items()]; pick = {}
        for r in dict.fromkeys(k[1] for k in d.index): pick[r] = (min((x, k[2]) for k, x in d.items() if k[1] == r)[1],)
        G.PICK = {(snr, 8, 64): pick}; G.CONF = True; G.NET = nets
        with Pool(4) as p: D = pd.DataFrame(p.map(test6, [((snr, 8), b) for b in range(100000, 103000)], chunksize=10))
        q = np.stack([D[k] for k in D if k[1].startswith('network')], 1); bn = ((wb @ q) * wr).sum(1); rows.append(dict(snr=snr, receiver='network 32, frozen', setting='', ber=q.mean(), lo=np.quantile(bn, .025), hi=np.quantile(bn, .975)))
        for k in D:
            if not k[1].startswith('network'): x = D[k].to_numpy(); b = wb @ x; r = bn / np.maximum(b, 1e-12) - 1; rows.append(dict(snr=snr, receiver=k[1], setting=str(k[2]), ber=x.mean(), lo=np.quantile(b, .025), hi=np.quantile(b, .975), network_relative=q.mean() / x.mean() - 1, rel_lo=np.quantile(r, .025), rel_hi=np.quantile(r, .975)))
        print(snr, time.time() - t0, flush=True)
    pd.DataFrame(tune).to_csv(HERE / 'sweep_tuning.csv', index=False, float_format='%.6g'); d = pd.DataFrame(rows); d.to_csv(HERE / 'sweep.csv', index=False, float_format='%.6g')
    print(d.pivot_table(index='receiver', columns='snr', values='ber', sort=False).round(4).to_string()); print(d[d.receiver != 'network 32, frozen'].pivot_table(index='receiver', columns='snr', values='network_relative', sort=False).round(2).to_string()); print(d[d.receiver != 'network 32, frozen'][['snr', 'receiver', 'network_relative', 'rel_lo', 'rel_hi']].round(3).to_string())
