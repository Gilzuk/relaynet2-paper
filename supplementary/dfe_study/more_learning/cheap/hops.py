"""Both hops: the relay decodes, re-encodes and forwards; the destination uses the same kind of receiver. Channels and noise of the second hop as in ../../transfer200/factory_link.py and coded.py.
python hops.py WORKDIR tune | dev | 5|20|40|70|echo | collect"""
import pipe, explore4_full as Q4; from pipe import *; import time
st = torch.load(CH / 'cheap.pt'); USE = {'3+12': [0, 1, 2], '12+64': [0, 2, 3]}; C3 = {}
for n in ('linear 3+12', 'linear 12+64'): m = Fuse(0, USE[n.split(' ')[1]]); m.load_state_dict(st[n]); C3[n] = m.eval()
N24 = Q4.Net(24); N24.load_state_dict(torch.load(ME / 'explore6.pt')['network 24']); N24.eval(); names = ['paper (product)', 'first look', 'cheap 3+12', 'cheap 12+64', 'network 24 (expensive)']; MU2 = .025
cur = {}; put = lambda *a: cur['v']; pipe.sim = put; Q4._m.sim = put; pipe.MU['hop2'] = Q4._m.MU['hop2'] = MU2
def link(w, b, snr):
    a = 10 ** (-snr / 20); info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200))
    if w == 'echo': x, H, N = c.inputs('Echo64', 10, 70, b); N = [np.r_[k, np.zeros(20000 - len(k))] for k in N]; D = 358
    else: g = np.random.default_rng([732414, b]); x = g.choice([-1., 1.], 20000); N = [(g.normal(size=m) + 1j * g.normal(size=m)) / np.sqrt(2) for m in (20000, 19995)]; N[1] = np.r_[N[1], np.zeros(5)]; H = pair(b, 120, 60, w); D = 22
    def hop(bits, k): t = c.source(bits, x[:P], x[P + 404 * F:]); y = c.forward(t, H[k], N[k] * a); t = t[:len(y)]; return bits, t, np.r_[t[:P], np.zeros(len(t) - P)], y, D
    return info, hop
def node(key, v, only=None):
    """decoded bits of the five receivers (or of one) for one received block, and the number of doubtful frames"""
    cur['v'] = v; torch.set_num_threads(1); o = [None] * 5; fl = []; one = lambda i: only is None or only == i
    with torch.no_grad():
        if only in (None, 1, 2, 3):
            i_, t, p, y, D = v; b = decode(mn(first(y, p, D, pipe.MU[key])[0], p)); o[1] = b
            if only != 1:
                d, e, fl, X, *_ = hard((key,), .009)
                for i, m in zip((2, 3), C3.values()):
                    r = b.copy()
                    if len(fl): r[fl] = vit(m(torch.tensor(X)).numpy())
                    o[i] = r
        if only in (None, 0, 4): Xf = Q4.looks((key, 0, 0))[0]; o[0] = decode(Xf[:, 0] * Xf[:, 1]); o[4] = decode(N24(torch.tensor(Xf)).numpy())
    return o, len(fl)
def trial(a):
    w, b, snr = a; info, hop = link(w, b, snr); R, f1 = node(w, hop(info, 0)); k2 = 'echo' if w == 'echo' else 'hop2'; cache = {}; r = []
    for i in range(5):
        k = R[i].astype('i1').tobytes()
        if k not in cache: cache[k] = node(k2, hop(R[i], 1))
        d, f2 = cache[k]; e = d[i] != info; r += [(R[i] != info).any(1).sum(), e.any(1).sum(), e.sum(), f2]
    return r + [f1]
def tune(a):
    b, snr = a; info, hop = link(20, b, snr); _, t, p, y, D = hop(info, 1); return [(lambda e: [e.any(1).sum(), e.sum()])(decode(mn(first(y, p, D, m)[0], p)) != info) for m in (.0125, .025, .05, .1, .2)]
if __name__ == '__main__':
    A_ = sys.argv[2]; T0 = time.time()
    if A_ == 'tune':
        for s in (12, 14): z = run(tune, [(255000 + b, s) for b in range(1500)]); print(s, 'dB, bad frames % for steps .0125 .025 .05 .1 .2:', (z[:, :, 0].mean(0) * 100 / F).round(4), 'bits', z[:, :, 1].mean(0).round(3))
    elif A_ == 'collect':
        rows = []; Z = {k: np.load(CH / f'hops_{k}.npz')['z'].astype(float) for k in ('5', '20', '40', '70', 'echo')}; Z['halls pooled'] = np.concatenate([Z[k] for k in ('5', '20', '40', '70')])
        for k, z in Z.items():
            q = z[:, :20].reshape(-1, 5, 4)
            for i, n in enumerate(names):
                r = dict(condition=k, receiver=n, trials=len(z), relay_bad_pct=q[:, i, 0].mean() * 100 / F, dest_bad_pct=q[:, i, 1].mean() * 100 / F, dest_ber=q[:, i, 2].mean() / 7600, blocks_ok_pct=100 * (q[:, i, 2] <= 7.6).mean(), doubtful_relay_pct=z[:, 20].mean() * 100 / F, doubtful_dest_pct=q[:, i, 3].mean() * 100 / F)
                for t, j in (('paper', 0), ('first', 1), ('net24', 4)): d = (q[:, i, 1] - q[:, j, 1]) * 100 / F; h = 1.96 * d.std(ddof=1) / len(d) ** .5; r |= {f'minus_{t}': d.mean(), f'{t}_lo': d.mean() - h, f'{t}_hi': d.mean() + h}
                d = (q[:, i, 2] - q[:, 0, 2]) / 7600; h = 1.96 * d.std(ddof=1) / len(d) ** .5; r |= dict(ber_minus_paper=d.mean(), ber_lo=d.mean() - h, ber_hi=d.mean() + h); rows.append(r)
        r = pd.DataFrame(rows); r.to_csv(CH / 'hops.csv', index=False, float_format='%.5g'); pd.set_option('display.width', 250); print(r.drop(columns=['trials', 'net24_lo', 'net24_hi']).round(5).to_string())
    else:
        dev = A_ == 'dev'; L = [(20, 256000, 200), ('echo', 256000, 60)] if dev else [(A_ if A_ == 'echo' else int(A_), 500000, 900 if A_ == 'echo' else 3000)]
        for w, b0, n in L:
            with Pool(4) as p_: z = np.array(p_.map(trial, [(w, b0 + b, 11 if w == 'echo' else 14) for b in range(n)], chunksize=5))
            if dev: q = z[:, :20].reshape(-1, 5, 4).mean(0); print(w, 'relay', (q[:, 0] * 100 / F).round(3), 'destination', (q[:, 1] * 100 / F).round(3), 'doubtful', (z[:, 20].mean() * 100 / F).round(2), (q[:, 3] * 100 / F).round(2), round(time.time() - T0), 's', flush=True)
            else: np.savez_compressed(CH / f'hops_{A_}.npz', z=z.astype('i4')); print(A_, round(time.time() - T0), 's')
