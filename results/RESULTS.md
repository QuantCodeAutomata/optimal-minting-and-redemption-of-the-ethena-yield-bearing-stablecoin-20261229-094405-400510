# Optimal Minting and Redemption of the Ethena Yield-Bearing Stablecoin

Matthew Lorig, 2026, arXiv:2612.11941v1 (version of December 9, 2026). Replication results.

All three experiments use only the model parameters of Table 1 and simulated Brownian
increments; no market data are involved. All runs use the paper's configuration.

**Verdicts.** *Reproduced*: the computed value rounds to the paper's value or lies
within 10% of it with the same sign. *Not reproduced*: opposite sign or more than 50%
apart. *Partially reproduced*: otherwise. For qualitative statements the verdict states
whether the described behaviour holds.

## Experiment 1: Numerical solution of the ten-coefficient HJB cascade and computation of the optimal feedback control coefficients

The ten monomial equations of the reduced HJB equation (8) under the quadratic ansatz
(Proposition 2) are solved jointly with a Newton-type method (Remark 3), and the four
coefficients of the optimal trading rate are formed from the solution (Section 5).

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| gamma_N | -14.1113 | -14.11 | reproduced |
| gamma_D | 185.9027 | 185.90 | reproduced |
| gamma_Z | 14.1136 | 14.11 | reproduced |
| gamma_0 | 2.6730 | 2.67 | reproduced |
| gamma_N + gamma_Z | 0.00231 | 0.002 | reproduced |

Solution (`exp1_coefficients.csv`):

| alpha_1 | alpha_2 | alpha_3 | alpha_4 | alpha_5 |
|---|---|---|---|---|
| -0.0070963 | 0.186788 | 0.014241 | 0.002791 | 4.424166 |

| alpha_6 | alpha_7 | alpha_8 | alpha_9 | alpha_10 |
|---|---|---|---|---|
| 1.275942 | 1.180908 | -0.0080703 | 0.942075 | 15.385555 |

Checks (`exp1_metrics.json`):

- Largest residual of the ten equations: 3.6e-15.
- Substitution of the ansatz into the reduced HJB equation on 9,261 states: largest
  absolute residual 1.7e-12, largest relative residual 1.1e-12.
- The feedback rule agrees with the first-order condition of the value function to
  9.1e-13.
- From 3,000 random starting points two real roots are found, of which one has
  alpha_1 < 0 (`exp1_roots.csv`). That root also gives a stable closed loop.

## Experiment 2: Monte Carlo simulation of the closed-loop system under the optimal control: sample-path behavior and normalized P&L statistics

Euler-Maruyama simulation of (D, N, Z, X) with dt = 0.001 on [0, 1] from
(0.01, 90, 100, 0): one path for Figure 1 (`figure1_sample_paths.png`), with the
companion basis D^0 driven by the same Brownian path, and 100 independent replications
(Section 5).

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| Share of replications with positive X_T/(S N_T) | 1.00 | 1.00 | reproduced |
| Mean of X_T/(S N_T) | 0.0457 | 0.046 | reproduced |
| Standard deviation of X_T/(S N_T) | 0.0080 | 0.008 | reproduced |
| m - beta N_0 | 0.0055 | 0.0055 | reproduced |
| Time average of m - beta N_t, Figure 1 path | 0.00513 | 0.0055 | reproduced |
| Time average of D_t, mean over replications | 0.0068 | 0.0055 | partially reproduced |
| Time average of D_t^0, mean over replications | 0.0072 | 0.0055 | partially reproduced |
| mu * gamma_D | 0.0186 | 0.019 | reproduced |

| Statement of Section 5 | Computed | Verdict |
|---|---|---|
| D and D^0 are nearly indistinguishable | Figure 1 path: largest difference 0.0008, correlation 0.999; over 100 paths: largest difference 0.0012, lowest correlation 0.994 | reproduced |
| N tracks Z and the initial gap of 10 units is removed rapidly | gap below 1 unit at t = 0.161 on the Figure 1 path (median 0.134, latest 0.317 over 100 paths); root-mean-square gap afterwards 1.47 units on that path | reproduced |
| Normalized P&L drifts upward from zero | mean 0.022 at t = 0.5 and 0.046 at t = 1 | reproduced |

The smallest and largest terminal values over the replications are 0.0317 and 0.0656
(`exp2_metrics.json`). The basis itself fluctuates widely around its level: the
standard deviation of D along the Figure 1 path is 0.0054, and that path's time
average of D is 0.0013.

## Experiment 3: Stationary distribution of the closed-loop system: equilibrium, Lyapunov covariance, eigenvalue stability, and 2D marginal density ellipses

Deterministic equilibrium, eigenvalues of the closed-loop drift matrix A
(`exp3_drift_matrix.csv`), stationary covariance from
A Sigma + Sigma A' + C C' = 0 (`exp3_covariance.csv`), and the 1, 2 and 3 sigma
ellipses of the pairs (N, D), (D, Z) and (E, D) with E = N - Z
(`figure2_stationary_marginals.png`, Figure 2).

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| N* | 40,200 | 40,200 | reproduced |
| D* | -2 | -2 | reproduced |
| Eigenvalue 1 of A | -14.131 | -14.13 | reproduced |
| Eigenvalue 2 of A | -1.9985 | -2.00 | reproduced |
| Eigenvalue 3 of A | -2.499e-5 | -2.5e-5 | reproduced |
| sigma_N | 706.93 | 706.93 | reproduced |
| sigma_D | 0.03673 | 0.0367 | reproduced |
| sigma_Z | 707.28 | 707.28 | reproduced |
| Corr(N, D) | -0.9622 | -0.962 | reproduced |
| Corr(D, Z) | -0.9623 | -0.962 | reproduced |
| Corr(N, Z) | 0.9999991 | 0.9999991 | reproduced |
| sigma_E | 1.0115 | 1.01 | reproduced |
| Corr(E, D) | 0.365 | 0.36 | reproduced |
| beta * sigma_N | 0.0353 | 0.035 | reproduced |
| sigma_N / sigma_E | 699 | 700 | reproduced |
| Slow time scale 1/abs(eigenvalue 3) | 40,020 | 40,000 | reproduced |

The equilibrium target is Z* = 40,219.57, so E* = N* - Z* = -19.57; the paper does not
report a value for Z*. All eigenvalues are negative. The largest absolute residual of
the Lyapunov equation is 1.1e-8, against covariance entries of order 5e5
(`exp3_metrics.json`).

## Deviations from the paper

- **The n d equation (18).** Equation (18) as printed has gamma_N where collecting the
  n d monomial of equation (8) gives gamma_N (alpha_2 - 2 mu alpha_5). The collected
  form is implemented; it yields the coefficients reported in Section 5. With the
  printed form, the two roots that have alpha_1 < 0 give gamma_D of about -7,412 and
  -19,844 (`exp1_roots.csv`).
- **Notation.** Equations (20)-(28) write kappa for the mean-reversion speed of the
  basis; kappa = chi is used.
- **Details the paper does not specify.** Seed 42 for the Figure 1 path and root seed
  2026, spawned into 100 independent streams, for the replications; explicit Euler
  treatment of every term, including -c N dW in X; the sample standard deviation uses
  the divisor n - 1; solver starting point alpha_1 = -0.01, alpha_2 = 1, all others
  zero, with a residual tolerance of 1e-12.
- **Ellipse extents in Figure 2.** The ellipses follow the computed covariance matrix:
  the 1, 2 and 3 sigma ellipses of (E - E*, D - D*) reach 1.01, 2.02 and 3.03 in
  E - E*, as sigma_E = 1.01 of Section 5.1 requires. A 1 sigma range as narrow as
  0.15 in E - E* would contradict that value.
- **Level of the basis.** The time average of D over [0, 1] (0.0068) is above the
  crowded level 0.0055 around which Section 5 says the path fluctuates. The cause is
  the initial value D_0 = 0.01: with the same increments and D_0 = 0.0055 the averages
  are 0.0048 for D and 0.0053 for D^0 (`exp2_metrics.json`). The remaining difference
  between D and D^0 is the permanent impact -mu gamma of the control.

## Not reproduced

- The particular realization of Figure 1, and therefore its values at individual
  times, cannot be reproduced because the paper gives no random seed.
