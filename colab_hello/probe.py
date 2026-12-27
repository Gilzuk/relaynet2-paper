import subprocess, os, shutil, json, torch, numpy
r = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()[-600:]
o = dict(cpus=os.cpu_count(), nvcc=shutil.which('nvcc') or r('ls /usr/local/cuda*/bin/nvcc'), version=r('$(which nvcc || ls /usr/local/cuda/bin/nvcc) --version'), gcc=r('gcc --version | head -1'), gpu=r('nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv'), torch=torch.__version__, numpy=numpy.__version__, ram=r('free -g | head -2'))
print(json.dumps(o, indent=1)); json.dump(o, open('probe.json', 'w'))
