# Code

Python package + numbered scripts to reproduce all numbers in the paper.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The `pyscipopt` install can take a few minutes if SCIP needs to compile.
If that step fails on your platform, drop it from `requirements.txt`; the
HiGHS-only path in `src/miqp.py` does not need it.

## Run end-to-end

```bash
bash scripts/run_all.sh
```

Pass `--synthetic` to skip the yfinance download (use a documented synthetic
DJ30-like panel instead) or `--smoke` to run on 3 instances only as a sanity
check.

## Run a single stage

Each stage writes a CSV that is consumed by the next; you can re-run any
stage in isolation.

```bash
python scripts/01_build_panel.py [--synthetic]
python scripts/02_build_instances.py [--qubit-min 6 --qubit-max 18 --per-size 10]
python scripts/03_run_classical.py [--subset N] [--no-mip] [--no-ablation]
python scripts/04_run_qaoa.py     [--subset N] [--p-max 3] [--no-xy] [--no-uotila]
python scripts/05_run_diagnostics.py [--subset N]
python scripts/06_make_artifacts.py
```

## Importing in a notebook

```python
from src.instances import build_benchmark
from src.objective import choose_lambda
from src.exact import enumerate_objective
from src.bals import run_bals
```

Every method follows the same calling convention and returns a dataclass
with `.x`, `.f_lambda`, and timing metadata.

## Tested versions

* Python 3.10
* numpy 2.x, scipy 1.15, pandas 2.x, matplotlib 3.10
* qiskit 2.x, qiskit-aer 0.17 (used via numpy state-vector simulator only;
  no qiskit transpile / IBM-Q dependency)
* highspy 1.14, pulp 3.x, pyscipopt 6.x
