# all fits and tests on 4 cores (about 20 minutes): PYTHON=... bash run_all.sh
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1; PY=${PYTHON:-python3}; $PY run.py check
for s in 10 15; do for f in $(seq 0 17); do echo $s $f; done; done | xargs -P 4 -L 1 sh -c "[ -f checkpoints/\$($PY -c \"from run import *;print(name(FAM[\$1]))\")_\$0.npz ] || $PY run.py train \$0 \$1; $PY run.py test \$0 \$1"
echo 3 4 5 6 7 8 12 13 14 15 16 17 | xargs -n 1 -P 4 $PY wide.py; $PY analyse.py
