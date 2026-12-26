"""Writes colab_runner.ipynb: a Colab notebook that looks for tasks on GitHub and runs them (colab_runner.py)."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent; code = lambda t: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=t)
cells = [dict(cell_type='markdown', metadata={}, source='''# Task runner
Looks on GitHub every minute for new tasks (`colab_tasks/` on the branch `claude/letter-linearity`), runs them on the GPU and saves every result to the branch `colab-results`.

1. Runtime > Change runtime type > T4 GPU.
2. Key icon on the left (Secrets): `GITHUB_TOKEN`, a fine-grained token for `relaynet2-paper` only, Contents: Read and write, with notebook access on. Never paste it into a cell.
3. Runtime > Run all, and keep the tab open. To stop: Runtime > Interrupt execution. After a disconnect, run all again: finished steps are skipped.

This runs the code that is on that branch, so give write access to the repository only to people you trust.'''),
 code('import torch\nassert torch.cuda.is_available(), "Choose Runtime > Change runtime type > T4 GPU"\nprint(torch.cuda.device_count(), "x", torch.cuda.get_device_name())'),
 code('%%writefile github_sync.py\n' + (H / 'github_sync.py').read_text()), code('%%writefile colab_runner.py\n' + (H / 'colab_runner.py').read_text()),
 code('from google.colab import userdata\nfrom github_sync import Sync\nfrom colab_runner import watch\nhub = Sync(userdata.get("GITHUB_TOKEN"))\nprint("GitHub is ready")\nwatch(hub, gpus=torch.cuda.device_count())')]
(H / 'colab_runner.ipynb').write_text(json.dumps(dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(gpuType='T4'), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5)))
