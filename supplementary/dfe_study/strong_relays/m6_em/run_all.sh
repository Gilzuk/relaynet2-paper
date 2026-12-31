# the whole test on 4 cores: PYTHON=... bash run_all.sh
cd "$(dirname "$0")"; PY=${PYTHON:-python3}; mkdir -p counts results; bash build.sh; $PY run.py check
for c in "10 two" "10 reference" "0 reference" "5 reference" "15 reference" "20 reference" "10 A07" "10 A045" "10 signed" "10 complex" "10 drift" "10 clip" "10 fourth" "10 slow" "10 fast"; do for p in 0 1; do echo "$c $p 2"; done; done | xargs -P 4 -L 1 $PY run.py test
$PY run.py join; $PY analyse.py
