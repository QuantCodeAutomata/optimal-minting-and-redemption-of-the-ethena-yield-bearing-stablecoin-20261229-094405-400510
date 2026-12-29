# Optimal Minting and Redemption of the Ethena Yield-Bearing Stablecoin

Replication of Matthew Lorig, *Optimal Minting and Redemption of the Ethena
Yield-Bearing Stablecoin*, 2026, arXiv:2612.11941v1.

The paper studies how a delta-neutral carry protocol should trade when its own position
compresses the perpetual-spot basis and investor minting and redemption move its target
position. The optimal trading rate is linear in the position N, the basis D and the
target Z. This repository reproduces its numerical results:

| Experiment | Content | Paper |
|---|---|---|
| `exp.exp1_coefficients` | Ten-coefficient solution of the HJB equation and feedback coefficients | Proposition 2, Remark 3, Section 5 |
| `exp.exp2_monte_carlo` | Closed-loop simulation and normalized P&L over 100 replications | Section 5, Figure 1 |
| `exp.exp3_stationary` | Equilibrium, stability, stationary covariance and density ellipses | Section 5.1, Figure 2 |

Findings and deviations are in [`results/RESULTS.md`](results/RESULTS.md).

All inputs are the parameters of Table 1 and simulated Brownian increments; no market
data or API keys are needed. Each experiment runs in seconds.

## Setup

Python 3.12.

```bash
pip install -r requirements.txt
```

## Run

From the repository root:

```bash
python -m pytest
python -m exp.exp1_coefficients
python -m exp.exp2_monte_carlo
python -m exp.exp3_stationary
```

or all of the above with `bash reproduce.sh`. The experiments write tables (`.csv`),
metrics (`.json`) and figures (`.png`) to `results/`. The paper's full configuration is
the default.

## Layout

```
src/config.py       parameters and the paper's reported values
src/model.py        model parameters, feedback rule, controlled drifts
src/hjb.py          coefficient equations, Newton-type solve, HJB checks
src/simulation.py   Euler-Maruyama simulation and path statistics
src/stationary.py   equilibrium, drift matrix, Lyapunov covariance
src/evaluation.py   comparison with the paper and result files
src/plotting.py     Figures 1 and 2
data/generate_synthetic.py   Brownian increments
exp/                experiment scripts
tests/              unit and integration tests
```
