"""Writes colab_runner.ipynb from runner.py; --check: is it up to date?"""
import json, sys; from pathlib import Path
H = Path(__file__).resolve().parent; code = lambda t: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=t); out = H / 'colab_runner.ipynb'
cells = [dict(cell_type='markdown', metadata={}, source='''# Colab runner
Runs the jobs that Claude sessions put on any branch of the repository (branches with a `.colab.json`), several at a time, and saves status and results to GitHub.

1. Runtime > Change runtime type > T4 GPU.
2. Key icon on the left (Secrets): `GITHUB_TOKEN`, a fine-grained token for this repository only, Contents: Read and write, with notebook access on. Never paste it into a cell.
3. Runtime > Run all, and keep the tab open. To stop: Runtime > Interrupt execution. After a disconnect, run all again: finished steps are kept.

Only one Colab session can serve the repository at a time. Every branch with a `.colab.json` can run code here, so give write access to the repository only to people you trust.'''),
 code('import torch\nassert torch.cuda.is_available(), "Choose Runtime > Change runtime type > T4 GPU"\nprint(torch.cuda.device_count(), "x", torch.cuda.get_device_name())'), code('%%writefile runner.py\n' + (H / 'runner.py').read_text()),
 code('from google.colab import userdata\nfrom runner import GitHub, Runner\nREPO = "Gilzuk/relaynet2-paper"\nSLOTS = 2   # steps at the same time on each GPU\nRunner(GitHub(REPO, userdata.get("GITHUB_TOKEN")), gpus=torch.cuda.device_count(), slots=SLOTS).watch()')]
t = json.dumps(dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(gpuType='T4'), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5))
if sys.argv[1:] == ['--check']: sys.exit(0 if out.exists() and out.read_text() == t else 'colab_runner.ipynb is out of date: run make_notebook.py')
out.write_text(t)
