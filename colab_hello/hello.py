"""Tiny test of the Colab route: is there a GPU, and does its result come back?"""
import json, sys, time, torch
n = sys.argv[1]; gpu = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name() if gpu else 'none', flush=True)
x = torch.randn(2000, 2000, device='cuda' if gpu else 'cpu', generator=torch.Generator('cuda' if gpu else 'cpu').manual_seed(int(n)))
for k in range(6): x = torch.tanh(x @ x / 2000 ** .5); print('round', k, flush=True); time.sleep(10)
json.dump(dict(step=n, gpu=gpu, mean_abs=float(x.abs().mean())), open(f'result{n}.json', 'w'))
