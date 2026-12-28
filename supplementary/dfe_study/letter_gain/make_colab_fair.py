"""Writes gru_colab_fair.ipynb: trains the recurrent receivers on a Colab GPU and saves each one to the GitHub branch colab-results."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent; md = lambda t: dict(cell_type='markdown', metadata={}, source=t); code = lambda t: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=t)
cells = [md('''# Improved receiver: training on a GPU
Runtime > Change runtime type > T4 GPU, then Runtime > Run all.

**Results go to GitHub if a token is available, otherwise to a zip file that the last cell downloads.** For GitHub, once:
1. Make a token at https://github.com/settings/personal-access-tokens/new : Repository access > Only select repositories > `relaynet2-paper`; Permissions > Contents > **Read and write**. Choose a short expiry.
2. In Colab, click the key icon on the left (Secrets), add a secret named `GITHUB_TOKEN`, paste the token and switch on notebook access. Never paste it into a cell.

With GitHub, each network is saved to the branch `colab-results` when it finishes. If Colab disconnects, run all again: networks already saved there are skipped. To train them again, set `OVERRIDE`.\n\nWith several GPUs, one network is trained on each at the same time. A normal Colab T4 session has one GPU.'''),
 code('import torch\nassert torch.cuda.is_available(), "Choose Runtime > Change runtime type > T4 GPU"\nprint(torch.cuda.device_count(), "x", torch.cuda.get_device_name())'),
 code('%%writefile gru.py\n' + (H / 'gru.py').read_text()), code('%%writefile github_sync.py\n' + (H / 'github_sync.py').read_text()),
 code('''hub = None
try:
    from google.colab import userdata
    from github_sync import Sync
    hub = Sync(userdata.get("GITHUB_TOKEN"))
    print("GitHub is ready: results are saved to the branch colab-results")
except Exception as e:
    hub = None; print("GitHub is not available, results go to a zip file at the end. Reason:", type(e).__name__, e)
unsaved = []
def save(f):
    if hub is None:
        unsaved.append(f); return
    try: hub.push(f)
    except Exception as e: unsaved.append(f); print("upload failed, tried again at the end:", f, type(e).__name__, e)'''),
 code('!python gru.py speed'), code('WIDTHS = [10, 24, 32]\nOVERRIDE = False   # True: train all again; or a list such as ["h10_s1", "h24_s3"]'),
 code('''# hidden units, steps, frames per step, seed: fixed in PROTOCOL.md
import os, queue, subprocess, threading
os.makedirs("logs", exist_ok=True); os.makedirs("gru", exist_ok=True)
again = lambda n: OVERRIDE is True or (OVERRIDE and n in OVERRIDE)
local = {x[:-3] for x in os.listdir("gru")}      # networks trained in this session
if hub: hub.pull("gru")
jobs, failed, lock = queue.Queue(), [], threading.Lock()
for h in WIDTHS:
    for s in (1, 2, 3):
        n = f"h{h}_s{s}"
        if again(n) or not os.path.exists(f"gru/{n}.pt"): jobs.put((h, s, n))
        else:
            print("skipped, already trained:", n)
            if n in local: save(f"gru/{n}.pt")
def worker(gpu):
    while True:
        try: h, s, n = jobs.get_nowait()
        except queue.Empty: return
        log = f"logs/gru_t4_{n}.txt"
        with open(log, "w") as o:
            p = subprocess.Popen(["python", "-u", "gru.py", "train", str(h), "60000", "1024", str(s)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
            for line in p.stdout: print(f"GPU {gpu} {n}: {line}", end="", flush=True); o.write(line)
        if p.wait(): failed.append(n); print("training failed:", n); continue
        with lock: save(f"gru/{n}.pt"); save(log)        # one upload at a time
ts = [threading.Thread(target=worker, args=(i,)) for i in range(torch.cuda.device_count())]
for x in ts: x.start()
for x in ts: x.join()
print("failed:", failed or "none")'''),
 code('''# last step: the end marker on GitHub, or the zip file
retry, unsaved = unsaved, []
for f in retry:
    save(f)
if hub is not None and not unsaved and not failed:
    os.makedirs("logs", exist_ok=True); open("logs/gru_t4_done.txt", "w").write(f"widths {WIDTHS} finished on {torch.cuda.get_device_name()}\\n"); save("logs/gru_t4_done.txt")
if hub is None or unsaved:
    import shutil
    from google.colab import files
    os.makedirs("out", exist_ok=True); shutil.copytree("gru", "out/gru", dirs_exist_ok=True); shutil.copytree("logs", "out/logs", dirs_exist_ok=True)
    files.download(shutil.make_archive("gru_t4_fair", "zip", "out"))
else: print("all finished networks are on GitHub")''')]
(H / 'gru_colab_fair.ipynb').write_text(json.dumps(dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(gpuType='T4'), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5)))
(H / 'save_cell.py').write_text((H / 'github_sync.py').read_text() + (H / 'save_cell_tail.txt').read_text())      # one cell for a session that already runs
