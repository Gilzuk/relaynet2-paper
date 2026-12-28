# all fits and tests on 4 cores (about 20 minutes): PYTHON=... bash run_all.sh
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1; export PY=${PYTHON:-python3}; $PY run.py check
{ for f in $(seq 0 21); do echo 10 $f; done; for f in $(seq 0 17); do echo 15 $f; done; } | xargs -P 4 -L 1 sh -c 'n=$($PY -c "from run import *;print(name(FAM[$1]))"); [ -f checkpoints/${n}_$0.npz ] || $PY run.py train $0 $1; $PY run.py test $0 $1'
