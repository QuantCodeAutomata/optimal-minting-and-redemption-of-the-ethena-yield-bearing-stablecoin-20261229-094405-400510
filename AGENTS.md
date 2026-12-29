# Guide to the repository

Replication of M. Lorig, *Optimal Minting and Redemption of the Ethena Yield-Bearing
Stablecoin*, arXiv:2612.11941v1 (2026): the HJB coefficient solve, the closed-loop
simulation (Figure 1) and the stationary distribution (Figure 2).

## Layout

- `src/`: flat library modules. `hjb.py` holds the coefficient equations,
  `simulation.py` the Euler-Maruyama scheme, `stationary.py` the linear closed loop.
- `data/generate_synthetic.py`: the only source of random inputs.
- `exp/`: one script per experiment, calling `src/`.
- `tests/`: unit and integration tests.
- `results/`: tables, metrics, figures and `RESULTS.md`.

## Commands

```bash
pip install -r requirements.txt
python -m pytest
python -m pytest -m "not market_data"   # same set: no test uses market data
python -m exp.exp1_coefficients         # full paper configuration
python -m exp.exp2_monte_carlo          # full paper configuration
python -m exp.exp3_stationary           # full paper configuration
bash reproduce.sh                       # tests and all experiments
```

## Conventions

- Parameters live only in `src/config.py`, each with its meaning and source.
- Random inputs come only through `data/`; every run is seeded.
- No market data or API keys are used. If any are added, keys belong in an uncommitted
  `.env` file and data loading in `data/`.
- Tests run on synthetic inputs and check signs, timing (no look-ahead), known values
  and the paper's qualitative results.
- The n d equation is collected from equation (8) of the paper; the form printed in
  equation (18) is kept in `src/hjb.py` (`nd_form="printed"`) for comparison.
- Rerunning an experiment overwrites its files in `results/`. The numbers and verdicts
  in `results/RESULTS.md` are maintained by hand and must be checked against them.
