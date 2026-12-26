"""Version 2 of the switching scheme: the trigger compares each set of coefficients with its own normal level. See PROTOCOL.md. -> online_loop2.csv, online_loop2_events.csv"""
import numpy as np, pandas as pd, torch, gru, online_test as O
from collections import deque
H = O.HERE; N, W, DROP, TRY, SLACK, EVERY, DELAY, HARD = 256, 200, .12, 64, .2, 4, 500, .3
def run(good, line, pick):
    """HARD: no level can be measured below this. Returns one row per packet and the events"""
    now, bank, level, last, w, ev, out = 'first', ['first'], {}, deque(maxlen=W), None, [], []
    for t, k in enumerate(line):
        pilot = w is not None and len(w['idx']) < N and (t - w['t0']) % EVERY == 0
        if pilot:
            w['idx'].append(pick[t])
            if len(w['idx']) == TRY:                                              # stored sets first; the present one may simply be at its level
                sc = {n: good[n, k][w['idx']].mean() for n in bank}; fit = [n for n in bank if sc[n] >= level.get(n, HARD) - SLACK]
                if fit:
                    b = max(fit, key=sc.get); ev.append((t, 'false alarm' if b == now else f'stored set {b}'))
                    now = b; w = None; last.clear()
            if w and len(w['idx']) == N: w['ready'] = t + DELAY
        else: last.append(good[now, k][pick[t]])
        out.append((t, k, pilot, now, bool(good[now, k][pick[t]]) and not pilot, bool(good['first', k][pick[t]])))
        if w and w.get('ready') == t:
            h = w['idx'][:N // 5]
            if 'new' not in bank and good['new', k][h].mean() > good[now, k][h].mean(): now = 'new'; bank.append('new'); ev.append((t, 'switch to new set'))
            else: ev.append((t, 'kept')); level[now] = np.mean(last)
            w = None; last.clear()
        if w is None and len(last) == W:
            if now not in level: level[now] = np.mean(last)
            elif np.mean(last) < level[now] - DROP: w = dict(t0=t + 1, idx=[]); ev.append((t, 'trigger'))
    return out, ev
if __name__ == '__main__':
    torch.set_num_threads(4); c = np.load(H / 'online_frames.npz'); g = np.random.default_rng(33); rows = []; E = []; line = ['trained'] * 1000 + ['strong'] * 3000 + ['trained'] * 1500 + ['strong'] * 1000
    for q in (1, 2, 3):
        first = gru.load(H / f'gru/h10_s{q}.pt')
        for j in range(3):
            new = gru.Net(10); new.load_state_dict(torch.load(H / f'online_nets/strong8_n{N}_s{q}_p{j}.pt', weights_only=True)); good = {(n, k): O.err(x, c[f's_{k}8'], c[f'z_{k}8']) == 0 for n, x in (('first', first), ('new', new.eval())) for k in ('trained', 'strong')}
            for r in range(10): o, ev = run(good, line, g.integers(0, 5000, len(line))); rows.append(pd.DataFrame(o, columns=['packet', 'site', 'pilot', 'set', 'correct', 'without']).assign(run=len(rows))); E += [dict(seed=q, pilots=j, stream=r, packet=t, event=e) for t, e in ev]
    d = pd.concat(rows); d['block'] = d.packet // 100; e = d.groupby('block').agg(site=('site', 'first'), pilots=('pilot', 'mean'), delivered=('correct', 'mean'), without=('without', 'mean')).reset_index(); e.to_csv(H / 'online_loop2.csv', index=False, float_format='%.6g'); E = pd.DataFrame(E); E.to_csv(H / 'online_loop2_events.csv', index=False)
    d['part'] = np.digitize(d.packet, [1000, 4000, 5500]); print(d.groupby('part')[['pilot', 'correct', 'without']].mean().round(3)); E['part'] = np.digitize(E.packet, [1000, 4000, 5500]); E['after'] = E.packet - E.part.map({0: 0, 1: 1000, 2: 4000, 3: 5500}); print(E.groupby(['part', 'event']).after.agg(['count', 'median', 'min', 'max'])); print(e.iloc[::3].round(3).to_string())
