"""python ablate.py tune nb|rc FOLDER -> FOLDER/abl_w.pkl (thresholds, on the threshold packets); python ablate.py test nb|rc CHANNEL FOLDER PACKETS_GLOB OUT; python ablate.py collect OUT -> ablation.csv, decoder_cost.csv, checksum.csv"""
import sys; A = sys.argv[1:]; from test import *; from points import *; import costs, glob, decide; KD = dict(nb=(3, 5), rc=(2, 3)); FAST = (1, 5, 10, 20)
nets = lambda F, w: [pickle.load(open(f'{F}/sel_{w}_16_{q}.pkl', 'rb')) for q in range(3)]; lin = lambda F, w: pickle.load(open(f'{F}/sel_{w}_0_0.pkl', 'rb'))
class faster:
    """a decoder that needs k times fewer cycles"""
    def __init__(s, k): s.k = k
    def __enter__(s):
        s.old = decide.cost
        def c(w, H): v = [float(x) for x in costs.cost(w, H)]; return np.array([x / s.k if i in KD[w] else x for i, x in enumerate(v)])
        decide.cost = c; rx_sel_cost = c; globals()['cost'] = c
    def __exit__(s, *a): decide.cost = s.old; globals()['cost'] = s.old
NOJOINT = 2 ** 31 - 1
def alone(w, s, t): i = 1 if w == 'nb' else 2; u = [np.zeros_like(v) if j == i else v for j, v in enumerate(s)]; return u, [NOJOINT if j == i else x for j, x in enumerate(t)]
def job(a):
    """thresholds of one rule; a: (kind, name, seed, k)"""
    kind, nm, q, k = a; s = mod[W_].scores(nets(F_, W_)[q], D_[0]) if kind in ('set', 'network', 'alone') else mod[W_].scores(lin(F_, W_), D_[0]) if nm == 'linear' else info(W_, D_[0]) if nm in ('information', 'lazy') else best_path(W_, D_[0]) if nm == 'decoder' else one(W_, D_[0], pickle.load(open(f'{F_}/sel_{W_}_-1_0.pkl', 'rb'))['pick'])
    if kind == 'set': s = only(s, SETS[W_][nm])
    if nm == 'lazy': s = only(s, lazy(W_))
    L = WIDE[W_] if k is None else [PRICE[W_]] if kind == 'network' else [p for p in WIDE[W_] if PRICE[W_] / 8 <= p <= PRICE[W_] * 4]; sel, H = (1, 16) if kind == 'network' else (1, 0) if nm == 'linear' else (0, 0)
    if kind == 'alone': i = 1 if W_ == 'nb' else 2; s = [np.full_like(v, 0) if j == i else v for j, v in enumerate(s)]; return a, tune_alone(W_, s, D_[0], L)
    with faster(k or 1): return a, tune(W_, s, D_[0], L, sel, H)
def tune_alone(w, s, d, L):
    """the simple stage only, never a joint attempt: thresholds of its decoder"""
    import decide as D; o = D.out; D.out = lambda w, d, s, t, sel, H=0, closed=True: o(w, d, *alone(w, s, t), sel, H, closed)
    try: return D.tune(w, s, d, L, 1, 16)
    finally: D.out = o
if A[0] == 'tune':
    import multiprocessing as mp; W_, F_ = A[1:]; D_ = [data(W_, load([f'{F_}/thr_{W_}_{c}.npz' for c in TRAIN[W_]])[0])]
    J = [('set', k, q, None) for k in SETS[W_] for q in range(3)] + [('rule', k, 0, None) for k in ('information', 'lazy', 'decoder', 'one', 'linear')] + [('alone', 'simple', q, None) for q in range(3)] + [('network', 'network', q, k) for q in range(3) for k in FAST] + [('rule', k, 0, f) for k in ('information', 'decoder', 'linear') for f in FAST]
    with mp.get_context('fork').Pool(4) as p:
        R = {}
        for a, t in p.imap_unordered(job, J): R[a] = t; print(a, flush=True)
    pickle.dump(R, open(f'{F_}/abl_{W_}.pkl', 'wb')); print('tuned', flush=True)
RIVALS = ('linear', 'one', 'information', 'lazy', 'decoder', 'before_decoding', 'inside_decoder', 'before_joint', 'all_but_joint')
def reach(x, y, q):
    """cycles of a rule at the share q of correct packets, from its lower convex hull (the full receiver is one of its points); and whether the rule reaches q at all"""
    h = hull(x, y); return np.interp(q, *h), bool(h[0].min() <= q <= h[0].max())
if A[0] == 'test':
    w, ch, F, G, O = A[1:]; Zf = [np.load(f) for f in sorted(glob.glob(G.format(w=w, c=ch)))]; o = np.concatenate([z['o'] for z in Zf]); real = o[:, 13 if w == 'nb' else 0].max() > 1
    if real: import crc; a, b, false = crc.views(w, o)
    else: a = b = o; false = np.zeros((len(o), 1), bool)
    d, bad = data(w, a), false.any(1); R = pickle.load(open(f'{F}/abl_{w}.pkl', 'rb')); rk = pickle.load(open(f'{F}/sel_{w}_-1_0.pkl', 'rb')); N, LN = nets(F, w), lin(F, w); n = len(o)
    z = lambda r: np.stack([r[0] & ~bad, r[1]], 1).astype(np.float64); sc = {('n', q): mod[w].scores(N[q], d) for q in range(3)}; S = dict(linear=mod[w].scores(LN, d), information=info(w, d), decoder=best_path(w, d), one=one(w, d, rk['pick'])); S['lazy'] = only(S['information'], lazy(w))
    H0 = [np.zeros_like(v) for v in S['decoder']]; X = dict(full=z(out(w, d, H0, [LO] * NQ[w], 0))[:, None], perfect=z(perfect(w, d))[:, None], simple=z(simple(w, d))[:, None])
    X['network'] = np.stack([z(out(w, d, sc['n', q], N[q]['T'][N[q]['main']], 1, 16)) for q in range(3)], 1); C_ = lambda r, k: (1, 0) if k == 'linear' else (0, 0)
    for k in RIVALS:
        if k in SETS[w]: X[k] = np.mean([[z(out(w, d, only(sc['n', q], SETS[w][k]), t, 0, 0)) for t in R['set', k, q, None]] for q in range(3)], 0).transpose(1, 0, 2)
        else: X[k] = np.stack([z(out(w, d, S[k], t, *C_(0, k))) for t in R['rule', k, 0, None]], 1)
    L = WIDE[w]; X['simple_stop'] = np.stack([z(out(w, d, *alone(w, sc['n', q], R['alone', 'simple', q, None][L.index(PRICE[w])]), 1, 16)) for q in range(3)], 1)
    g = np.random.default_rng(42); B = 400; W = g.multinomial(n, np.full(n, 1 / n), B).astype(np.float32) / n; Wt = g.multinomial(3, np.full(3, 1 / 3), B) / 3
    def stats(m):
        f, p, q = m['full'][0], m['perfect'][0], m['network'][0]; r = dict(saved=1 - q[1] / f[1], lost=f[0] - q[0], of_perfect=(f[1] - q[1]) / (f[1] - p[1]), against_simple=1 - q[1] / m['simple'][0, 1], more_than_simple=q[0] - m['simple'][0, 0])
        for k in RIVALS: e, c = reach(*np.r_[m[k], m['full']].T, q[0]); r['saved_' + k] = 1 - e / f[1]; r['against_' + k] = 1 - q[1] / e
        return r
    def means(X, W=None, Wt=None):
        if W is None: m = {k: v.mean(0) for k, v in X.items()}; m['network'] = m['network'].mean(0, keepdims=True); return m
        b = {k: (W @ v.reshape(n, -1).astype(np.float32)).reshape(B, *v.shape[1:]).astype(np.float64) for k, v in X.items()}; b['network'] = np.einsum('bt,bti->bi', Wt, b['network'])[:, None]; return [{k: v[i] for k, v in b.items()} for i in range(B)]
    m = means(X); r = dict(receiver=w, channel=ch, n=n, real_checksum=real) | {k + '_' + x: m[k][0, i] * (1 if i == 0 else 1e-6) for k in ('simple', 'full', 'network', 'perfect') for i, x in enumerate(('correct', 'M'))} | dict(zip(('simple_stop_correct', 'simple_stop_M'), m['simple_stop'].mean(0) * [1, 1e-6])) | stats(m) | {'covered_' + k: reach(*np.r_[m[k], m['full']].T, m['network'][0, 0])[1] for k in RIVALS}
    Bs = [stats(v) for v in means(X, W, Wt)]
    for k in Bs[0]: r[k + '_lo'], r[k + '_hi'] = np.quantile([v[k] for v in Bs], [.025, .975])
    db, dt = data(w, a), data(w, b); fa, ft = out(w, db, H0, [LO] * NQ[w], 0), out(w, dt, H0, [LO] * NQ[w], 0); q = N[0]; na, nt = (out(w, x, mod[w].scores(q, x), q['T'][q['main']], 1, 16) for x in (db, dt))
    r |= dict(wrong_decodings=int((~dt['ok']).sum()), passed_wrong=int(false.sum()), packets_with=int(bad.sum()), full_correct_ideal=ft[0].mean(), network_correct_ideal=nt[0].mean(), full_M_ideal=ft[1].mean() / 1e6, network_M_ideal=nt[1].mean() / 1e6, network0_correct=(na[0] & ~bad).mean(), network0_M=na[1].mean() / 1e6)
    pd.DataFrame([r]).to_csv(f'{O}/abl_{w}_{ch}.csv', index=False); Q = []; J = np.unique(np.r_[0:n]); mm = lambda r: np.array([(r[0] & ~bad).mean(), r[1].mean()])
    for k in FAST:                      # cycles of the decoder divided by k; thresholds chosen again, networks not trained again
        with faster(k):
            f, s, p = mm(out(w, d, H0, [LO] * NQ[w], 0)), mm(simple(w, d)), mm(perfect(w, d)); e = np.mean([mm(out(w, d, sc['n', q], R['network', 'network', q, k][0], 1, 16)) for q in range(3)], 0); u = dict(receiver=w, channel=ch, faster=k, M_simple=s[1] / 1e6, M_full=f[1] / 1e6, M_network=e[1] / 1e6, saved=1 - e[1] / f[1], lost=f[0] - e[0], saved_perfect=1 - p[1] / f[1])
            for v in ('linear', 'information', 'decoder'): x = np.array([mm(out(w, d, S[v], t, *C_(0, v))) for t in R['rule', v, 0, k]]); y, c = reach(*np.r_[x, f[None]].T, e[0]); u['saved_' + v] = 1 - y / f[1]; u['covered_' + v] = c
            Q.append(u)
    pd.DataFrame(Q).to_csv(f'{O}/fast_{w}_{ch}.csv', index=False); print(w, ch, n, flush=True)
if A[0] == 'collect':
    O = A[1]; rd = lambda k: pd.concat([pd.read_csv(f'{O}/{k}_{w}_{c}.csv') for w, C in (('rc', ('TDL-A30', 'TDL-B100', 'TDL-C300', 'robot1')), ('nb', ('EPA', 'ETU', 'EVA', 'robot1'))) for c in C if Path(f'{O}/{k}_{w}_{c}.csv').exists()])
    a, f = rd('abl'), rd('fast'); dst = Path(A[2]) if len(A) > 2 else HM; a.to_csv(dst / 'ablation.csv', index=False, float_format='%.6g'); f.to_csv(dst / 'decoder_cost.csv', index=False, float_format='%.5g'); pd.set_option('display.width', 250); print(a[[c for c in a if not c.endswith(('_lo', '_hi'))]].set_index(['receiver', 'channel']).T.to_string()); print(f.groupby(['receiver', 'faster']).mean(numeric_only=True).round(4).to_string())

