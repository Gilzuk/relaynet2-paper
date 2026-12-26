"""Writes gru_colab_fair.ipynb: trains the recurrent receivers on a Colab GPU and saves each one to the GitHub branch colab-results."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent; md = lambda t: dict(cell_type='markdown', metadata={}, source=t); code = lambda t: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=t)
cells = [md('''# Improved receiver: training on a GPU, results saved to GitHub
**Once, before the first run**
1. Make a token at https://github.com/settings/personal-access-tokens/new : Repository access > Only select repositories > `relaynet2-paper`; Permissions > Contents > **Read and write**. Choose a short expiry.
2. In Colab, click the key icon on the left (Secrets), add a secret named `GITHUB_TOKEN`, paste the token and switch on notebook access. Never paste it into a cell.
3. Runtime > Change runtime type > T4 GPU.

Then Runtime > Run all. Each network is saved to the branch `colab-results` when it finishes. If Colab disconnects, run all again: finished networks are skipped.'''),
 code('import torch\nassert torch.cuda.is_available(), "Choose Runtime > Change runtime type > T4 GPU"\nprint(torch.cuda.get_device_name())'),
 code('%%writefile gru.py\n' + (H / 'gru.py').read_text()), code('%%writefile github_sync.py\n' + (H / 'github_sync.py').read_text()),
 code('from google.colab import userdata\nfrom github_sync import Sync\nhub = Sync(userdata.get("GITHUB_TOKEN"))\nhub.pull("gru")\nprint("GitHub is ready")'),
 code('!python gru.py speed'), code('WIDTHS = [10, 24, 32]'),
 code('''# hidden units, steps, frames per step, seed: fixed in PROTOCOL.md
import os, subprocess
for h in WIDTHS:
    for s in (1, 2, 3):
        f = f"gru/h{h}_s{s}.pt"
        if os.path.exists(f):
            continue
        os.makedirs("logs", exist_ok=True); log = f"logs/gru_t4_h{h}_s{s}.txt"
        with open(log, "w") as o:
            p = subprocess.Popen(["python", "gru.py", "train", str(h), "60000", "1024", str(s)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                print(line, end=""); o.write(line)
        assert p.wait() == 0, "training failed, see the messages above"
        hub.push(f); hub.push(log)
open("logs/gru_t4_done.txt", "w").write(f"widths {WIDTHS} finished on {torch.cuda.get_device_name()}\\n"); hub.push("logs/gru_t4_done.txt")''')]
(H / 'gru_colab_fair.ipynb').write_text(json.dumps(dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(gpuType='T4'), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5)))
