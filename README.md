# SQOPE: Score-based Queue-aware Optimization for Prioritized Escalation

Code, data and results of the paper

> V. Blanco. *Score-Based Queue-Aware Optimization for Prioritized Escalation with Backlog Guarantees.* 2026.

SQOPE decides together a classifier that gives a score to each case, the threshold to send a case to review, and the number of
reviewers, with a limit on the probability of a large backlog.

## Content

| Folder | Content |
|---|---|
| `code/` | Model, methods and experiments |
| `data/` | Data of the building complaints, and instructions to get the fraud data ([details](data/README.md)) |
| `results/` | Results of each instance and method |

| File in `code/` | Content | In the paper |
|---|---|---|
| `sqope.py` | Mixed-integer exponential-cone model (MOSEK), exact thresholds and staffing for a given score, evaluation of a policy | Model |
| `search.py` | Local search on the direction of the score | Policies of SQOPE |
| `methods.py` | SQOPE and the benchmark methods, selection of `C`, cost at an equal service level | Methods |
| `branchcut.py` | Exact branch and cut with separability, capacity and learning inequalities (Gurobi, one or two lanes) | Solution of the model |
| `bigm.py` | The big-M model in Gurobi, with linearized cones | Solution of the model |
| `compare.py`, `compare_tables.py` | Computational comparison of the approaches, and its tables | Solution of the model |
| `cones.py`, `cones.c` | Branch and bound on the direction of the score (few features, one lane) | |
| `gradient.py` | Benchmark: the linear score trained with gradients on a smoothed objective | |
| `synthetic.py` | Synthetic instances | Results on synthetic data |
| `nyc.py` | Building complaints of New York City | Results on real data |
| `ieee.py` | E-commerce fraud (IEEE-CIS) | Results on real data |
| `congestion.py` | Differences of congestion between the types of cases | Results on real data |
| `sizes.py` | Sizes of the instances and the models | Table of sizes |
| `validity.py` | Service levels for several values of the parameters | Validity of the service levels |
| `tradeoffs.py` | SQOPE solved with MOSEK from the local search: base cases, service levels, trade-offs, solution times and two review lanes | Computational experiments |
| `check_theorem.py` | Numerical check of the order of Theorem 3 | |
| `dependence.py` | Dependence between the shifts of the real data | Validity of the service levels |

## Use

Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
cd code
python nyc.py 8          # 8 processes
```

`synthetic.py`, `ieee.py` and `validity.py` are run in the same way. MOSEK is only needed for `tradeoffs.py` and
`check_theorem.py`. The searches stop after a given number of evaluations and the seeds are fixed, so the results do not depend on the speed
of the computer. Other versions of the packages can give small differences. The results of the paper were obtained with Python 3.13,
NumPy 2.2, pandas 3.0 and scikit-learn 1.6 (`requirements-paper.txt`).

The experiments with MOSEK are the longest ones (they need a license, free for academia). They can be stopped and continued later:

```bash
./run_tradeoffs.sh check    # packages, data and some results of the paper
./run_tradeoffs.sh          # all the runs
```

The computational comparison of the approaches (branch and cut, MOSEK, MOSEK with our inequalities, the big-M model in Gurobi, and the
branch and bound for few features) needs MOSEK, Gurobi and a C compiler. The license of Gurobi is also free for academia: it is obtained in
its web page for each computer, and it is installed with the command `grbgetkey`.

```bash
./run_compare.sh check       # packages, licenses, and small instances where all the approaches must agree
./run_compare.sh             # results/compare.csv, 705 runs of at most one hour with two threads (days)
./run_compare.sh tables      # tables and figure in LaTeX, also with part of the runs
```

The runs are ordered in five blocks with one instance of each dataset, so the results are balanced if they are stopped before the end.
Nothing else should run on the computer at the same time. `python branchcut.py` checks the branch and cut against the enumeration of all
the orders of the cases in small instances. `results/branchcut.csv` has the first comparison with MOSEK, with shorter time limits.

A small example:

```python
import synthetic
from methods import fit, assess

train, test = synthetic.generate(1000, bursts=1, long_reviews=1)
setting = synthetic.setting()
policy = fit("SQOPE", train, 1.0, setting, evals=500)
result = assess(policy, test, setting.par)
print(policy[0].r, result["cost_per_shift"], result["P_B_ge_b"])
```

## Results

Each row of the files in `results/` is a method in an instance: selected `C`, average test cost per shift (`cost`), the same cost at an equal
service level (`cost_equal`), reviewers (`r`, `r_equal`), share of test shifts at the limit on the backlog (`limit`), and share of the
value of the positives that is found (`value_found`).

The review times, costs and limits of the fraud data are simulated or chosen by the author, as explained in the paper.

In `results/validity.csv`, `limit_test` and `limit_train` are the shares of shifts at the limit on the backlog, `independent_test` and
`independent_train` are the same shares when the shifts are drawn at random, and `work_test` and `work_train` are the average work per shift.

## License

The code is distributed under the [MIT license](LICENSE). The data of the building complaints belong to the City of New York and are
published in NYC Open Data. The fraud data are subject to the rules of the Kaggle competition and are not included.
