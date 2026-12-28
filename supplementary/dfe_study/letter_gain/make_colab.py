"""Writes mc_colab.ipynb, a self-contained notebook that runs mc.py on Google Colab (CPU). The code and networks are embedded."""
import base64, io, json, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent; b = io.BytesIO()
with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in ['gain.cpp', 'core.py', 'explore3.py', 'explore4.py', 'explore5.py', 'explore6.py', 'sweep.py', 'mc.py', 'sweep_tuning.csv', 'mc/fit.npz']: z.write(H / f, f)
s = base64.b64encode(b.getvalue()).decode()
md = lambda t: dict(cell_type='markdown', metadata={}, source=t); code = lambda t, **m: dict(cell_type='code', metadata=m, execution_count=None, outputs=[], source=t)
cells = [md('# SNR sweep, more Monte Carlo frames\nRuntime > Run all. A CPU runtime is enough; a GPU does not help.\n\nEach run needs its own `PART` number (1, 2, 3, ...) so that its frames are new. Part 0 is already done and part 9 was a test. The last cell downloads `mc_part.zip`.'),
 code('PART = 1          # a number not used before\nFRAMES = 20000    # per SNR point; fix it before you start\nSNRS = ""         # for example "16 18 20"; empty = all points from 0 to 20 dB'),
 code('import base64, io, zipfile\nDATA = "' + s + '"\nzipfile.ZipFile(io.BytesIO(base64.b64decode(DATA))).extractall("letter_gain")\nprint("unpacked")', cellView='form'),
 code('%cd letter_gain\n!python mc.py run {PART} {FRAMES} {SNRS}'),
 code('!python mc.py merge\n!zip -q mc_part.zip mc/part*.npz\ntry:\n    from google.colab import files\n    files.download("mc_part.zip")\nexcept ImportError:\n    print("saved as letter_gain/mc_part.zip")')]
(H / 'mc_colab.ipynb').write_text(json.dumps(dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5)))
