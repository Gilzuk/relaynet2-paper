"""What coordination is worth: every set of decision places, thresholds chosen alone or together, networks trained on the value of going on. Same classifiers, inputs and threshold packets as before; nothing here uses test packets except 'test'.
python policy.py tune nb|rc FOLDER -> pol_w.pkl; python policy.py value nb|rc SEED FOLDER -> val_w_SEED.pkl; python policy.py test nb|rc CHANNEL FOLDER GLOB OUT; python policy.py collect OUT [DEST]
subsets: a decision that is left out always goes on; all 32 (RedCap) and 64 (NB-IoT) sets with the first training, the eight unions of the three families with all three trainings.
alone: every threshold is chosen with all other decisions left out, at the same price, then all are used together. own cost: go on when probability x price > cycles of that step alone, no tuning. together: coordinate search over all thresholds (the letter).
value: one pass backwards over the decisions. For every training packet the outcome of going on and of stopping under the later decisions is known; G = cycles + price x lost. A network with the same size and inputs learns the sign of G(stop) - G(go), weighted by its size, i.e. whether price x dP > dC. Then thresholds together."""
import sys; A = sys.argv[1:]; from test import *; from points import *; import crc, itertools, torch, multiprocessing as mp
FAM = dict(nb=dict(before=(0, 2), inside=(4, 5), joint=(1, 3)), rc=dict(before=(0, 3), inside=(1, 4), joint=(2,)))
nets = lambda F, w: [pickle.load(open(f'{F}/sel_{w}_16_{q}.pkl', 'rb')) for q in range(3)]; lin = lambda F, w: pickle.load(open(f'{F}/sel_{w}_0_0.pkl', 'rb'))
PLACE = dict(nb=(1, 3, 4, 6, 2, 5), rc=(1, 2, 3, 4, 5))          # number of each decision in Fig. 1 of the letter
families = lambda w: {'+'.join(c): tuple(sorted(sum((FAM[w][k] for k in c), ()))) for r in range(1, 4) for c in itertools.combinations(FAM[w], r)}
def alone_(w, s, d, L, sel, H):
    """every threshold with all others left out"""
    T = [tune(w, only(s, (k,)), d, L, sel, H) for k in range(NQ[w])]; return [[T[k][i][k] for k in range(NQ[w])] for i in range(len(L))]
def owncost(w, H, L):
    """thresholds on the scores (log-odds in integers) from the cycles of the step alone; a RedCap decoding counts with all its rounds"""
    C = cost(w, H); c = (C[3] + C[4] + C[5], C[6] + C[7] + C[3] + C[4] + C[5], C[3] + C[4] + C[5], C[6] + C[7] + C[3] + C[4] + C[5], C[5], C[5]) if w == 'nb' else (C[2] + 20 * C[3], 16 * C[3], C[4] + C[1] + C[2] + 20 * C[3], C[2] + 20 * C[3], 16 * C[3])
    return [[int(np.log((x / m) / max(1 - x / m, 1e-9)) * (4096 * 4096 if H else 65536)) for x in c] for m in L]
def job(a):
    kind, k, q = a; d = D_[0]; w = W_; L = WIDE[w]; o = lin(F_, w) if q == 'lin' else nets(F_, w)[q]; H = 0 if q == 'lin' else 16; s = mod[w].scores(o, d)
    return a, tune(w, only(s, k), d, L if kind == 'family' else MU[w][:7], 1 if len(k) == NQ[w] else 0, H) if kind in ('set', 'family') else alone_(w, s, d, L, 1, H) if kind == 'alone' else tune(w, s, d, L, 1, H)
def G_(w, d, s, t, lam): c, k = out(w, d, s, t, 1, 16); return k + lam * (1 - c)
def advantage(w, d, s, t, k, lam):
    """G(stop) - G(go) at decision k for every packet (and attempt)"""
    r = []; big = 2 ** 31 - 2
    for i in range(s[k].shape[1] if s[k].ndim > 1 else 1):
        v = []
        for x in (LO + 1, big): u = [z.copy() for z in s]; (u[k][:, i] if u[k].ndim > 1 else u[k])[...] = x; tt = list(t); tt[k] = 0; u[k] = np.where(u[k] == x, x, u[k] - t[k] if t[k] > LO else 0) if u[k].ndim > 1 else u[k]; v.append(G_(w, d, u, tt, lam))
        r.append(v[0] - v[1])
    return np.stack(r, 1) if s[k].ndim > 1 else r[0]
def fit_value(x, adv, seed, steps=10000):
    """same network as selector.fit, weighted cross-entropy"""
    u = adv != 0; x, adv = x[u].astype(np.float32), adv[u]; m, s = x.mean(0), x.std(0) + 1e-6; torch.manual_seed(seed); T, Y, W = torch.tensor((x - m) / s).float(), torch.tensor(adv > 0).float(), torch.tensor(abs(adv) / abs(adv).mean()).float(); n = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)); o = torch.optim.Adam(n.parameters(), 1e-2)
    for i in range(steps):
        for q in o.param_groups: q['lr'] = 1e-2 * (1 - i / steps) + 1e-5
        j = torch.randint(0, len(T), (1024,)); l = (torch.nn.functional.binary_cross_entropy_with_logits(n(T[j])[:, 0], Y[j], reduction='none') * W[j]).mean(); o.zero_grad(); l.backward(); o.step()
    return m, s, n
def quantize(o, k, m, s, n, ni):
    N = o['W1'].shape[2]; w = n[0].weight.detach().numpy() / s; b = n[0].bias.detach().numpy() - w @ m; q = np.clip(np.round(w * 65536), -32767, 32767); o['W1'][k] = np.concatenate([q, np.zeros((16, N - ni))], 1).astype(np.int64); o['B1'][k] = np.round(b * 65536 + ((w * 65536) - q) @ m).astype(np.int64); o['W2'][k] = np.clip(np.round(n[2].weight.detach().numpy()[0] * 4096), -32767, 32767).astype(np.int64); o['B2'][k] = int(np.round(n[2].bias.item() * 4096 * 4096))
if A[0] == 'tune':
    W_, F_ = A[1:]; D_ = [data(W_, load([f'{F_}/thr_{W_}_{c}.npz' for c in TRAIN[W_]])[0])]; full = tuple(range(NQ[W_])); J = [('family', k, q) for k in families(W_).values() for q in range(3)] + [('alone', (), q) for q in (0, 1, 2, 'lin')] + [('all', (), q) for q in (0, 1, 2, 'lin')] + [('set', c, 0) for r in range(1, NQ[W_]) for c in itertools.combinations(full, r)]; R = {}; t0 = time.time() if 'time' in globals() else 0
    with mp.get_context('fork').Pool(4) as p:
        for a, t in p.imap_unordered(job, J): R[a] = t; print(a, flush=True)
    pickle.dump(R, open(f'{F_}/pol_{W_}.pkl', 'wb')); print('TUNED', W_, flush=True)
if A[0] == 'value':
    torch.set_num_threads(1); w, q, F = A[1], int(A[2]), A[3]; d = data(w, load([f'{F}/tr{p}_{w}_{c}.npz' for p in range(5) for c in TRAIN[w]])[0]); th = data(w, load([f'{F}/thr_{w}_{c}.npz' for c in TRAIN[w]])[0]); o = nets(F, w)[q]; t = list(o['T'][o['main']]); o = {k: (v.copy() if hasattr(v, 'copy') else v) for k, v in o.items()}; X = inputs(w, d); NI = mod[w].NI; lam = PRICE[w]
    for k in ((5, 3, 2, 1, 4, 0) if w == 'nb' else (4, 3, 2, 1, 0)):
        s = mod[w].scores(o, d); a = advantage(w, d, s, t, k, lam); x = X[k].reshape(-1, X[k].shape[-1])[:, :NI[k]]; m, sd, n = fit_value(x, a.ravel(), q); quantize(o, k, m, sd, n, NI[k]); t[k] = 0; print(w, q, 'decision', k, 'states', int((a != 0).sum()), 'go is better', round(float((a > 0).sum() / (a != 0).sum()), 3), flush=True)
    s = mod[w].scores(o, th); o['zero'] = t; o['T'] = tune(w, s, th, MU[w], 1, 16); pickle.dump(o, open(f'{F}/val_{w}_{q}.pkl', 'wb')); print('VALUE', w, q, flush=True)
if A[0] == 'test':
    w, ch, F, G, O_ = A[1:]; o = np.concatenate([np.load(f)['o'] for f in sorted(glob.glob(G.format(w=w, c=ch)))]); a, _, false = crc.views(w, o) if o[:, 13 if w == 'nb' else 0].max() > 1 else (o, o, np.zeros((len(o), 1), bool)); d, bad = data(w, a), false.any(1); n = len(o); L, R = WIDE[w], pickle.load(open(f'{F}/pol_{w}.pkl', 'rb')); N, LN = nets(F, w), lin(F, w); C = PRICE[w]
    z = lambda r: np.stack([r[0] & ~bad, r[1]], 1).astype(np.float64); S = {q: mod[w].scores(N[q], d) for q in range(3)}; S['lin'] = mod[w].scores(LN, d); V = [pickle.load(open(f'{F}/val_{w}_{q}.pkl', 'rb')) for q in range(3)]; SV = [mod[w].scores(v, d) for v in V]
    H0 = [np.zeros_like(v) for v in S[0]]; X = dict(full=z(out(w, d, H0, [LO] * NQ[w], 0))[:, None]); X['network'] = np.stack([z(out(w, d, S[q], N[q]['T'][N[q]['main']], 1, 16)) for q in range(3)], 1); HH = lambda q: 0 if q == 'lin' else 16
    curve = lambda s, T, q, sel=1: np.stack([z(out(w, d, s, t, sel, HH(q) if sel else 0)) for t in T], 1); mean = lambda f: np.mean([f(q) for q in range(3)], 0)
    for nm, k in families(w).items():
        if len(k) < NQ[w]: X['places ' + nm] = mean(lambda q: curve(only(S[q], k), R['family', k, q], q, 0))
    X['network together'] = mean(lambda q: curve(S[q], R['all', (), q], q)); X['network alone'] = mean(lambda q: curve(S[q], R['alone', (), q], q)); X['linear together'] = curve(S['lin'], R['all', (), 'lin'], 'lin'); X['linear alone'] = curve(S['lin'], R['alone', (), 'lin'], 'lin')
    X['network own cost'] = mean(lambda q: curve(S[q], owncost(w, 16, L), q)); X['linear own cost'] = curve(S['lin'], owncost(w, 0, L), 'lin'); X['value'] = np.mean([curve(SV[q], V[q]['T'], q) for q in range(3)], 0)
    hullat = lambda m, q: (lambda h: (np.interp(q, *h), bool(h[0].min() <= q <= h[0].max())))(hull(*m.T)); g = np.random.default_rng(43); B = 400; W = g.multinomial(n, np.full(n, 1 / n), B).astype(np.float32) / n; Wt = g.multinomial(3, np.full(3, 1 / 3), B) / 3; r = []
    mb = {k: (W @ v.reshape(n, -1).astype(np.float32)).reshape(B, *v.shape[1:]).astype(float) for k, v in X.items()}; mb['network'] = np.einsum('bt,bti->bi', Wt, mb['network']); m0 = {k: v.mean(0) for k, v in X.items()}; m0['network'] = m0['network'].mean(0)
    for k in X:
        if k in ('full', 'network'): continue
        y, c = hullat(np.r_[m0[k], m0['full']], m0['network'][0]); e = [1 - mb['network'][i][1] / hullat(np.r_[mb[k][i], mb['full'][i]], mb['network'][i][0])[0] for i in range(B)]; lo, hi = np.quantile(e, [.025, .975]); r.append(dict(receiver=w, channel=ch, n=n, policy=k, saved=1 - y / m0['full'][0, 1], fewer=1 - m0['network'][1] / y, lo=lo, hi=hi, covered=c, saved_network=1 - m0['network'][1] / m0['full'][0, 1]))
    pairs = [('network together', 'network alone'), ('linear together', 'linear alone'), ('network together', 'network own cost'), ('linear together', 'linear own cost'), ('value', 'network together')]          # first against second, both as curves, at the delivery of the network
    for a_, b_ in pairs: f = lambda m, q: 1 - hullat(np.r_[m[a_], m['full']], q)[0] / hullat(np.r_[m[b_], m['full']], q)[0]; e = [f({k: v[i] for k, v in mb.items()}, mb['network'][i][0]) for i in range(B)]; r.append(dict(receiver=w, channel=ch, n=n, policy=f'{a_} against {b_}', fewer=f(m0, m0['network'][0]), lo=np.quantile(e, .025), hi=np.quantile(e, .975)))
    pd.DataFrame(r).to_csv(f'{O_}/pol_{w}_{ch}.csv', index=False); full = tuple(range(NQ[w])); u = []; q0 = z(out(w, d, S[0], N[0]['T'][N[0]['main']], 0, 0)).mean(0)
    for rr in range(1, NQ[w]):          # every set of places, first training, no cycles for deciding on either side
        for k in itertools.combinations(full, rr): m = np.array([z(out(w, d, only(S[0], k), t, 0, 0)).mean(0) for t in R['set', k, 0]]); y, c = hullat(np.r_[m, m0['full']], q0[0]); u.append(dict(receiver=w, channel=ch, places=''.join(str(PLACE[w][i]) for i in sorted(k, key=lambda i: PLACE[w][i])), number=rr, saved=1 - y / m0['full'][0, 1], fewer=1 - q0[1] / y, covered=c))
    pd.DataFrame(u).to_csv(f'{O_}/sets_{w}_{ch}.csv', index=False); print(w, ch, 'done', flush=True)
if A[0] == 'collect':
    O_, dst = A[1], Path(A[2]) if len(A) > 2 else HM; rd = lambda k: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{O_}/{k}_*.csv'))]); p, s = rd('pol'), rd('sets'); p.to_csv(dst / 'coordination.csv', index=False, float_format='%.5g'); s.to_csv(dst / 'all_sets.csv', index=False, float_format='%.5g'); pd.set_option('display.width', 220)
    print(p.pivot_table(index='policy', columns=['receiver', 'channel'], values='fewer').round(3).to_string()); print(p.pivot_table(index='policy', columns=['receiver', 'channel'], values='lo').round(3).to_string()); print('not covered', p[p.covered == False][['receiver', 'channel', 'policy']].drop_duplicates().to_string()); g = s.groupby(['receiver', 'number', 'places'])[['saved', 'fewer']].mean().reset_index(); print(g.sort_values('saved', ascending=False).groupby(['receiver', 'number']).head(2).sort_values(['receiver', 'number']).round(3).to_string())
