#!/bin/zsh
# Computational comparison of the approaches (see code/compare.py). Safe to stop and run again: it continues with the missing runs.
#   ./run_compare.sh check           packages, licenses, and small instances where all the approaches must agree (one minute)
#   ./run_compare.sh                 all the runs, with one process for every two performance cores
#   ./run_compare.sh 6               the same with 6 processes
#   ./run_compare.sh tables          tables and figure in LaTeX with the runs that are finished
#   SQOPE_SECONDS=1800 ./run_compare.sh      another time limit for each run (3600 seconds by default)
#   ./run_compare.sh --without-fraud [6]     only the public data
# The times are only valid if nothing else is running: do not use it at the same time as run_tradeoffs.sh.
cd "${0:A:h}"
set -e
PY=${PYTHON:-python3}
if [[ "$1" == "tables" ]]; then cd code; exec "$PY" compare.py tables; fi
"$PY" - <<'P'
import importlib.util, sys
print("Python", sys.version.split()[0], "at", sys.executable)
if sys.version_info < (3, 11): sys.exit("Python 3.11 or later is needed")
miss = [m for m in ("numpy", "pandas", "scipy", "sklearn", "mosek", "gurobipy") if importlib.util.find_spec(m) is None]
if miss: sys.exit("Missing packages: " + " ".join(miss) + "\nInstall them with: python3 -m pip install -r requirements-paper.txt")
import gurobipy as gp, mosek
try:
    with mosek.Env() as e, e.Task() as t: t.optimize()
except mosek.Error as e: sys.exit("MOSEK license problem (usually ~/mosek/mosek.lic): " + str(e))
print("MOSEK", ".".join(map(str, mosek.Env.getversion())), "and its license: ok")
try:                                         # larger than the limit of the license included in the package
    with gp.Env(params={"OutputFlag": 0}) as e, gp.Model(env=e) as m:
        m.addVars(3000, ub=1, obj=1); m.optimize()
except gp.GurobiError as e: sys.exit("Gurobi license problem (usually ~/gurobi.lic, see README.md): " + str(e))
print("Gurobi", ".".join(map(str, gp.gurobi.version())), "and its license: ok")
P
command -v cc >/dev/null || { echo "A C compiler is needed: xcode-select --install"; exit 1; }
N=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || getconf _NPROCESSORS_ONLN)
N=$(( N > 1 ? N / 2 : 1 ))                                                   # two threads for each process
if [[ "$1" == "check" ]]; then cd code; exec "$PY" -W ignore compare.py check "$N"; fi
if pgrep -f "tradeoffs.py|compare.py [0-9]" >/dev/null; then
  echo "Other experiments are running on this computer, and the times would not be valid. Wait until they finish."; exit 1
fi
FRAUD=(); [[ "$1" == "--without-fraud" ]] && { FRAUD=(--without-fraud); shift; }
if [[ ! -e data/train_transaction.csv && ${#FRAUD} == 0 ]]; then
  echo "The fraud data are missing: put train_transaction.csv in the folder data (see data/README.md),"
  echo "or use --without-fraud to run only the public data."; exit 1
fi
N=${1:-$N}
AWAKE=(); command -v caffeinate >/dev/null && AWAKE=(caffeinate -i)
cd code
set -o pipefail
$AWAKE "$PY" -W ignore compare.py "$N" $FRAUD 2>&1 | tee -a ../results/compare.log
echo "The results are in results/compare.csv. The tables are obtained with: ./run_compare.sh tables"
