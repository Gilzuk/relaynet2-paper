"""Writes gru_colab.ipynb: trains the recurrent receiver on a Colab GPU with gru.py."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent; md = lambda t: dict(cell_type='markdown', metadata={}, source=t); code = lambda t: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=t)
cells = [md('# Improved receiver: training on a GPU\nRuntime > Change runtime type > T4 GPU, then Runtime > Run all.\n\nTrains three networks of 32 units and one of 64. The last cell downloads `gru_t4.zip`. If you stop early, run only the last cell: finished networks are kept.'),
 code('import torch\nassert torch.cuda.is_available(), "Choose Runtime > Change runtime type > T4 GPU"\nprint(torch.cuda.get_device_name())'), code('%%writefile gru.py\n' + (H / 'gru.py').read_text()), code('!python gru.py speed'),
 code('# hidden units, steps, frames per step, seed: fixed in PROTOCOL.md\n!python gru.py train 32 60000 1024 1\n!python gru.py train 32 60000 1024 2\n!python gru.py train 32 60000 1024 3\n!python gru.py train 64 60000 1024 1'),
 code('!zip -q gru_t4.zip gru/*.pt && ls -la gru_t4.zip\nfrom google.colab import files\nfiles.download("gru_t4.zip")')]
(H / 'gru_colab.ipynb').write_text(json.dumps(dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(gpuType='T4'), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5)))
