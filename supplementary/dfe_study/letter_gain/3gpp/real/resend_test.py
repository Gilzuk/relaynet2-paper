"""Try again on the same samples, or wait for the resend? PROTOCOL.md, fifth part. F: packets of resend.py; G: selectors of the letter (train.py, first copy, unchanged).
The receiver keeps the samples of the first copy. If it made no joint attempt then and makes one on the second copy, one on the first copy comes first and is paid for ("late" in ../redcap/harq_test.py). A wrong packet that passes the checksum is lost, and nobody asks for a resend.
simple: never detects jointly. wait: only the simple stage on the first copy, everything on the second, nothing skipped. wait_network: the same with networks (first copy: decisions before and inside the decoder, thresholds tuned for this receiver; second copy: all decisions, trained on its own failures).
full: joint detection on both copies, nothing skipped. linear, network: the receivers of the letter on the first copy, the same decisions trained again for the second copy on their own failures.
python resend_test.py train nb|rc KIND H SEED F G (KIND now|wait) -> F/second_*.pkl; explore nb|rc F G (threshold packets); test nb|rc F G te|op -> F/resend_{te|op}_w.csv (te: main setting, op: a better link, about 10% of the packets fail at first); collect F -> resend.csv"""
import sys; A_ = sys.argv[1:]; sys.argv = ['x']; import decide as DC; from decide import *; import crc, glob, selector, pandas as pd, torch; sys.argv = ['x', *A_]
CH = dict(rc=('TDL-A30', 'TDL-B100', 'TDL-C300', 'robot1'), nb=('EPA', 'ETU', 'EVA', 'robot1')); MODES = ('static', 'new'); HUGE = 2 ** 40; JOINT = dict(rc=2, nb=1); IN = dict(rc=(0, 1), nb=(0, 4)); NAMES = ('right_first', 'resend', 'right', 'cycles_first', 'cycles', 'attempts')
_P = lambda p: pd.read_csv(T3 / p).cycles.to_numpy(float); ADD_RC, (NOISE, PUT, ADD) = _P('redcap/harq_parts.csv'), _P('chip/harq_parts.csv')
C1 = lambda w, H: np.array(cost(w, H), float)
def C2(w, H):
    c = C1(w, H).copy()
    if w == 'rc': c[1:4] = ADD_RC
    else: c[0] += NOISE + PUT + ADD; c[7] += PUT + ADD
    return c
def view(w, o): a, _, f = crc.views(w, o); return data(w, a), f
def zeros(w, d): return [np.zeros_like(v) for v in best_path(w, d)]
def play(w, d, s, t, C, sel, extra=0.):
    """-> the checksum passed, joint attempts, cycles. extra: cycles of a joint attempt on the first copy that must come first"""
    if w == 'rc': r = rc_sel.run(s, d, t); return r[0], r[1], rc_sel.cycles(r, C, sel) + r[1] * extra
    r = run_closed(s, d['ok'], t, d['closed']); return r[0], r[3], rx_sel.cycles(r, C, sel) + (0 if sel else r[1] * C[4]) + (r[3] > 0) * extra
def plain(w, d, C):
    if w == 'rc': return d['ok'][:, 0], C[0] + C[1] + C[2] + d['it'][:, 0] * C[3]
    cl = d['closed'][:, 0]; return np.where(cl > 0, cl == 3, d['ok'][:, 0]), C[0] + C[3] + C[4] + (cl == 0) * C[5]
def second(w, p, at):
    """second copy after a first copy with 'at' joint attempts; p, at: only the packets that are sent again -> inputs and outcomes, false passes, extra cycles"""
    n = len(p); i = np.arange(n)
    if w == 'nb':
        q = p.reshape(n, 5, 73); r = q[i, np.maximum(at, 1)].copy(); k = [*range(14), 68]; r[:, k] = q[i, at][:, k]; d, f = view(w, r); return d, f, (at == 0) * (C1('nb', 0)[6] + PUT)
    m = 3 + rc.IT; h = p[:, :4 * m].reshape(n, 2, 2, m); h = np.stack([h[i, at, 0], h[:, 1, 1]], 1); b = p[:, 4 * m:].reshape(n, rc.NB_, 7); s = (h[:, :, 0] >> 1) & 1; return dict(ok=s.astype(bool), it=h[:, :, 1], weak=h[:, :, 2], bad=h[:, :, 3:], b0=b[:, :, :3], bt=b[:, :, None, 3:]), (s == 1) & (h[:, :, 0] & 1 == 0), (at == 0) * C1('rc', 0)[4]
def policy(w, o, p, one, two):
    d, f1 = view(w, o); n = len(o)
    if one == 'simple': ok, c = plain(w, d, C1(w, 0)); at = np.zeros(n, int)
    elif one is None: ok, at, c = play(w, d, zeros(w, d), [LO] * NQ[w], C1(w, 0), 0)
    else: ok, at, c = play(w, d, mod[w].scores(one, d), one['use'], C1(w, one['H']), 1)
    ok, c, at = ok.astype(bool), np.array(c, float), np.asarray(at, int); m = ~ok; e, f2, x = second(w, p[m], at[m]); c1 = c.copy(); right = ok & ~f1.any(1); fin = right.copy(); a2 = np.zeros(m.sum(), int)
    if two == 'simple': k, v = plain(w, e, C2(w, 0))
    elif two is None: k, a2, v = play(w, e, zeros(w, e), [LO] * NQ[w], C2(w, 0), 0, x)
    else: k, a2, v = play(w, e, mod[w].scores(two, e), two['use'], C2(w, two['H']), 1, x)
    fin[m] = k.astype(bool) & ~f2.any(1); c[m] += v; tot = at.copy(); tot[m] += a2 + (a2 > 0) * (at[m] == 0)
    if w == 'nb': c[m] += PUT * np.maximum(at[m], 1) + NOISE
    return np.stack([right, m, fin, c1, c, tot], 1).astype(np.float32)
def letter(G, w, H, q): o = pickle.load(open(f'{G}/sel_{w}_{H}_{q}.pkl', 'rb')); o['use'] = o['T'][o['main']]; return o
def files(F, w, tag, chs): return [(c, f) for c in chs for f in sorted(glob.glob(f'{F}/{tag}*_{w}_{c}.npz'))]
def waiting(F, G, w, q):
    """networks of the letter, but no joint attempt on the first copy: its two decisions tuned again on the threshold packets"""
    o = letter(G, w, 16, q); D = [np.load(f)['o'] for _, f in files(F, w, 'thr', TRAIN[w])]; d, _ = view(w, np.concatenate(D)); s = mod[w].scores(o, d); C = C1(w, 16); g = [np.r_[LO, np.quantile(s[i], np.r_[.002, .005, .01, .02, .03, .05, .075, np.arange(.1, .61, .025)]).astype(np.int64)] for i in IN[w]]; best = (np.inf, None); ok1 = None
    for a in g[0]:
        for b in g[1]:
            t = [LO] * NQ[w]; t[IN[w][0]], t[IN[w][1]], t[JOINT[w]] = int(a), int(b), HUGE; k, _, c = play(w, d, s, t, C, 1); v = c.mean() + PRICE[w] * (1 - k.mean())
            if v < best[0]: best = (v, t)
    o['use'] = best[1]; return o
def failures(F, w, tag, one):
    """second copies of the packets that the receiver 'one' did not deliver"""
    E, X = [], []
    for _, f in files(F, w, tag, TRAIN[w]):
        z = np.load(f); d, _ = view(w, z['o']); ok, at, _ = play(w, d, mod[w].scores(one, d), one['use'], C1(w, one['H']), 1); m = ~ok.astype(bool)
        for mode in MODES: e, _, x = second(w, z[mode][m], np.asarray(at, int)[m]); E.append(e); X.append(x)
    return {k: np.concatenate([e[k] for e in E]) for k in E[0]}, np.concatenate(X)
if A_[0] == 'train':
    w, kind, H, q, F, G = A_[1], A_[2], int(A_[3]), int(A_[4]), *A_[5:]; torch.set_num_threads(1); one = waiting(F, G, w, q) if kind == 'wait' else letter(G, w, H, q); e, _ = failures(F, w, 'tr', one); th, x = failures(F, w, 'thr', one); rx_sel.fit = lambda a, y, h, s: selector.fit(a, y, h, s, 10000 if h else 4000)
    o = train_nb(e, H, q) if w == 'nb' else rc_sel.train(e, H, q); DC.out = lambda w, d, s, t, sel, H=0: (lambda r: (r[0], r[2]))(play(w, d, s, t, C2(w, H), sel, x)); o['T'] = tune(w, mod[w].scores(o, th), th, MU[w], 1, H); o['main'] = MU[w].index(PRICE[w]); o['use'] = o['T'][o['main']]
    pickle.dump(dict(one=one, two=o), open(f'{F}/second_{w}_{kind}_{H}_{q}.pkl', 'wb')); print(w, kind, H, q, 'trained on', len(e['ok']), 'thresholds on', len(th['ok']), one['use'], o['use'], flush=True)
if A_[0] in ('explore', 'test'):
    w, F, G = A_[1:4]; test = A_[0] == 'test'; tag = A_[4] if test else 'thr'; torch.set_num_threads(1); S2 = lambda k, H, q: (lambda z: (z['one'], z['two']))(pickle.load(open(f'{F}/second_{w}_{k}_{H}_{q}.pkl', 'rb'))); V = dict(simple=[('simple', 'simple')], wait=[('simple', None)], wait_network=[S2('wait', 16, q) for q in range(3)], full=[(None, None)], linear=[S2('now', 0, 0)], network=[S2('now', 16, q) for q in range(3)]); rows = []; g = np.random.default_rng(45)
    for ch in (CH if test else TRAIN)[w]:
        Z = [np.load(f) for _, f in files(F, w, tag, [ch])]; o = np.concatenate([z['o'] for z in Z]); n = len(o); W = g.multinomial(n, np.full(n, 1 / n), 1000).astype(np.float32) / n; Wq = g.multinomial(3, np.full(3, 1 / 3), 1000) / 3
        for mode in MODES:
            p = np.concatenate([z[mode] for z in Z]); X = {k: np.stack([policy(w, o, p, *a) for a in v]) for k, v in V.items()}; M = {k: v.mean((0, 1), dtype=np.float64) for k, v in X.items()}; B = {k: np.stack([W @ x for x in v], 1) for k, v in X.items()}; B = {k: np.einsum('rq,rqc->rc', Wq, b) if b.shape[1] == 3 else b[:, 0] for k, b in B.items()}; ci = lambda v: np.quantile(v, [.025, .975])
            for k in V:
                r = dict(setting=dict(te='main', op='better link', thr='threshold packets')[tag], receiver=w, second_channel=mode, channel=ch, policy=k, n=n) | dict(zip(NAMES, M[k]))
                for ref in ('full', 'wait_network', 'linear'):
                    a, b, x, y = M[k], M[ref], B[k], B[ref]
                    for nm, val, bs in ((f'saved_vs_{ref}', 1 - a[4] / b[4], 1 - x[:, 4] / y[:, 4]), (f'lost_vs_{ref}', b[2] - a[2], y[:, 2] - x[:, 2]), (f'resends_vs_{ref}', a[1] - b[1], x[:, 1] - y[:, 1])): r[nm] = val; r[nm + '_lo'], r[nm + '_hi'] = ci(bs)
                j = lambda v: v[..., 4] + PRICE[w] * (1 - v[..., 2]); r['cost_vs_linear'] = j(M[k]) / j(M['linear']); r['cost_vs_linear_lo'], r['cost_vs_linear_hi'] = ci(j(B[k]) / j(B['linear'])); rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(f"{F}/{'resend_' + tag if test else 'explore'}_{w}.csv", index=False, float_format='%.6g'); pd.set_option('display.width', 250); print(t.groupby(['second_channel', 'policy'], sort=False)[[*NAMES, 'saved_vs_full', 'lost_vs_full', 'resends_vs_full', 'saved_vs_wait_network', 'lost_vs_wait_network', 'cost_vs_linear']].mean().round(4).to_string())
if A_[0] == 'collect':
    RX, PJ = dict(rc=335.607, nb=222.134), 1e6 * 15e-3 / 450e6                                         # uJ for one reception and per cycle, the figures of energy.py: an estimate, neither simulated nor measured
    t = pd.concat([pd.read_csv(f'{A_[1]}/resend_{k}_{w}.csv') for k in ('te', 'op') for w in ('rc', 'nb')]); assert len(t) == 2 * 2 * 2 * 4 * 6; t['energy_uJ'] = t.cycles * PJ + (1 + t.resend) * t.receiver.map(RX); t.to_csv(HM / 'resend.csv', index=False, float_format='%.6g')
    n = t[t.policy == 'network']; m = n[n.setting == 'main']; say = lambda k, ok, x: print(k, 'held' if ok else 'FAILED', x); lim = lambda a, b: m.receiver.map(dict(rc=a, nb=b)); r3 = lambda v: v.round(4).tolist()
    say('W1', (m.resends_vs_wait_network_hi <= -lim(.10, .15)).all(), r3(m.groupby('receiver').resends_vs_wait_network_hi.max())); say('W2', (m[['lost_vs_wait_network_hi', 'lost_vs_full_hi']] <= .005).all(axis=None), r3(m.groupby('receiver')[['lost_vs_wait_network_hi', 'lost_vs_full_hi']].max().stack()))
    say('W3', (m.saved_vs_full_lo >= lim(.40, .30)).all() and (m.resends_vs_full_hi <= .005).all(), r3(m.groupby('receiver').saved_vs_full_lo.min()) + r3(m.groupby('receiver').resends_vs_full_hi.max())); g = m.groupby(['receiver', 'second_channel']).saved_vs_wait_network.mean(); say('W4', (g['rc'].abs() <= .10).all() and g['nb'].between(-.60, -.10).all(), g.round(4).to_dict())
    o = n[n.setting == 'better link'].groupby(['receiver', 'second_channel'])[['resends_vs_wait_network', 'lost_vs_wait_network', 'lost_vs_full']].mean(); say('W5', (o.resends_vs_wait_network['rc'] <= -.10).all() and (o.resends_vs_wait_network['nb'] <= -.15).all() and (o[['lost_vs_wait_network', 'lost_vs_full']] <= .005).all(axis=None), '\n' + o.round(4).to_string())
