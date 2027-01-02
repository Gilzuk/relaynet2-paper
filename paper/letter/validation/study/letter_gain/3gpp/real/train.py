"""python train.py nb|rc H SEED FOLDER -> FOLDER/sel_w_H_SEED.pkl; H = 0: linear rule; H = -1: thresholds of the decoder rule and of the one-number rule"""
import sys; A = sys.argv[1:]; from decide import *; import torch, time
torch.set_num_threads(1); w, H, seed, F = A[0], int(A[1]), int(A[2]), A[3]; t0 = time.time(); D = data(w, load([f'{F}/tr{p}_{w}_{c}.npz' for p in range(5) for c in TRAIN[w]])[0]); th = data(w, load([f'{F}/thr_{w}_{c}.npz' for c in TRAIN[w]])[0])
L = MU[w]
if H >= 0: rx_sel.fit = lambda x, y, h, s: selector.fit(x, y, h, s, 10000 if h else 4000); o = train_nb(D, H, seed) if w == 'nb' else rc_sel.train(D, H, seed); o['T'] = tune(w, mod[w].scores(o, th), th, L, 1, H); o['main'] = L.index(PRICE[w]); o['MU'] = L
else: p = pick(w, D); o = dict(pick=p, one=tune(w, one(w, th, p), th, L), dec=tune(w, best_path(w, th), th, L), MU=L, main=L.index(PRICE[w])); print(p)
pickle.dump(o, open(f'{F}/sel_{w}_{H}_{seed}.pkl', 'wb')); print(w, H, seed, round(time.time() - t0), 's', flush=True)

