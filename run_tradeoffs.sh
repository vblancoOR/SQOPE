#!/bin/zsh
# Experiments with MOSEK (see code/tradeoffs.py). Safe to stop and run again: it continues with the missing runs.
#   ./run_tradeoffs.sh check         packages, data, and some results of the paper (a few minutes the first time)
#   ./run_tradeoffs.sh               all the runs, with one process for every two performance cores
#   ./run_tradeoffs.sh 8             the same with 8 processes
#   SQOPE_SECONDS=300 ./run_tradeoffs.sh     another time limit of MOSEK for each model (3600 by default)
#   ./run_tradeoffs.sh --without-fraud [8]   only the public data
cd "${0:A:h}"
set -e
PY=${PYTHON:-python3}
FRAUD=1; [[ "$1" == "--without-fraud" ]] && { FRAUD=0; shift; }
"$PY" - <<'P'
import importlib.util, sys
print("Python", sys.version.split()[0], "at", sys.executable)
if sys.version_info < (3, 11): sys.exit("Python 3.11 or later is needed")
miss = [m for m in ("numpy", "pandas", "scipy", "sklearn", "mosek") if importlib.util.find_spec(m) is None]
if miss: sys.exit("Missing packages: " + " ".join(miss) + "\nInstall them with: python3 -m pip install -r requirements-paper.txt")
import numpy, pandas, scipy, sklearn
have = dict(numpy=numpy.__version__, pandas=pandas.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)
print("Packages:", have)
if have != dict(numpy="2.2.2", pandas="3.0.0", scipy="1.15.1", sklearn="1.6.1"):
    print("WARNING: these are not the versions of the paper (requirements-paper.txt). The check tells if it matters.")
import mosek
try:
    with mosek.Env() as e, e.Task() as t: t.optimize()
except mosek.Error as e: sys.exit("MOSEK license problem (usually ~/mosek/mosek.lic): " + str(e))
print("MOSEK", ".".join(map(str, mosek.Env.getversion())), "and its license: ok")
P
if [[ ! -e data/train_transaction.csv && $FRAUD == 1 ]]; then
  echo "The fraud data are missing: put train_transaction.csv in the folder data (see data/README.md),"
  echo "or use --without-fraud to run only the public data."; exit 1
fi
N=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || getconf _NPROCESSORS_ONLN)
if [[ "$1" == "check" ]]; then
  cd code; exec "$PY" -W ignore tradeoffs.py check "$N"
fi
N=${1:-$(( N > 1 ? N / 2 : 1 ))}                  # MOSEK uses two threads per process
echo "Running with $N processes and a limit of ${SQOPE_SECONDS:-3600} seconds for each model"
AWAKE=(); command -v caffeinate >/dev/null && AWAKE=(caffeinate -i)
cd code
set -o pipefail
$AWAKE "$PY" -W ignore tradeoffs.py "$N" 2>&1 | tee -a ../results/tradeoffs.log
echo "Finished. The results are in results/: mosek_real.csv, mosek_synthetic.csv, bursts.csv, performance.csv and lanes.csv"
