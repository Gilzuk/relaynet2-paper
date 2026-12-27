"""Builds the simulator from ../../transfer200 in a temporary folder and runs sweep.py there. python colab_sweep.py hall|echo SNR"""
import os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent; T = H.parent.parent / 'transfer200'; W = Path(tempfile.mkdtemp()) / 'run'; shutil.copytree(T, W); G = 'g++ -O3 -ffast-math -march=native -fPIC -shared'.split()
for z in W.glob('*.zip'):
    for n in zipfile.ZipFile(z).namelist():
        k = n.split('/')[-1]
        if (k.startswith('small_1') or k == 'codedgrid_slow.npz') and not (W / k).exists(): (W / k).write_bytes(zipfile.ZipFile(z).read(n))
for n in ('stress', 'adapt', 'mobile', 'urban', 'teacher', 'coded', 'acquisition'): subprocess.run(G + [f'{n}.cpp', '-o', f"lib{'acq' if n == 'acquisition' else n}.so"], cwd=W, check=True)
subprocess.run(G + ['-std=c++17', 'implementation.cpp', '-o', 'impl2.so'], cwd=W, check=True); print('built', flush=True)
subprocess.run([sys.executable, str(H / 'sweep.py'), str(W), *sys.argv[1:]], check=True, env=os.environ | dict(OMP_NUM_THREADS='1', J=os.environ.get('J', '1')))
