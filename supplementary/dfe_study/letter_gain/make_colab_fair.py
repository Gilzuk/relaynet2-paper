"""Writes gru_colab_fair.ipynb: trains the recurrent receiver on a Colab GPU with gru.py."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent; md = lambda t: dict(cell_type='markdown', metadata={}, source=t); code = lambda t: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=t)
cells = [md('# Improved receiver: training on a GPU\nRuntime > Change runtime type > T4 GPU, then Runtime > Run all.\n\nTrains three networks of each width in WIDTHS. If you already trained the 32-unit networks with the earlier notebook, set WIDTHS = [10, 24]. The last cell downloads `gru_t4_fair.zip`. If you stop early, run only the last cell: finished networks are kept.'),
 code('import torch\nassert torch.cuda.is_available(), "Choose Runtime > Change runtime type > T4 GPU"\nprint(torch.cuda.get_device_name())'), code('%%writefile gru.py\n' + (H / 'gru.py').read_text()), code('!python gru.py speed'), code('WIDTHS = [10, 24, 32]'),
 code('# hidden units, steps, frames per step, seed: fixed in PROTOCOL.md. Networks that already exist are skipped.\nimport os\nfor h in WIDTHS:\n    for s in (1, 2, 3):\n        if not os.path.exists(f"gru/h{h}_s{s}.pt"):\n            !python gru.py train {h} 60000 1024 {s}'),
 code('!zip -q gru_t4_fair.zip gru/*.pt && ls -la gru_t4_fair.zip\nfrom google.colab import files\nfiles.download("gru_t4_fair.zip")')]
(H / 'gru_colab_fair.ipynb').write_text(json.dumps(dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(gpuType='T4'), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5)))
