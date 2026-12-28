"""Exploration on development blocks (seeds 1.10e9): python explore.py nb|rc CHANNEL N 'dict' 'dict' ...; et, en: largest error of the measured offsets (us, Hz); old: receiver of the letter, without the correction"""
import sys; AV = sys.argv[:]; from recv import *; import recv; sys.argv = ["x"]; import ast; from big import vector, load_sel, CH; import time
torch.set_num_threads(1); w, ch, n = AV[1], AV[2], int(AV[3]); sel = load_sel(w); f = recv.lib(w); f0 = rx.lib() if w == 'nb' else rc.lib(); g0 = rx.go if w == 'nb' else rc.go; B = 500
for q in AV[4:]:
    k = ast.literal_eval(q); et, en, old = k.pop('et', 0), k.pop('en', 0), k.pop('old', 0); V = []; r = np.random.default_rng(5)
    for i in range(n // B): s = make[w](ch, B, 1100000000 + i, **k)[0]; V.append(vector(w, g0(s, f0) if old else recv.go(w, s, f, s['tau'] + r.uniform(-et, et, B), s['nu'] + r.uniform(-en, en, B)), sel))
    k.update(et=et, en=en, old=old); v = np.concatenate(V).mean(0); no, nc = v[4:10:2].mean(), v[5:11:2].mean()
    print(f"{w} {ch:9s} {str(k):62s} simple {100*v[2]:.1f} full {100*v[0]:.1f} net {100*no:.1f} lin {100*v[10]:.1f} | saved net {100*(1-nc/v[1]):.1f} lin {100*(1-v[11]/v[1]):.1f} | Mc full {v[1]/1e6:.2f}", flush=True)
