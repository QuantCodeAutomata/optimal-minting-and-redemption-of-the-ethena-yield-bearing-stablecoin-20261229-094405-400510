"""Experiment parameters for Lorig (2026), "Optimal Minting and Redemption of the
Ethena Yield-Bearing Stablecoin" (arXiv:2612.11941)."""

# ---------------------------------------------------------------------------
# Model parameters (all experiments), paper Table 1
# ---------------------------------------------------------------------------
RHO = 0.05  # discount rate, 1/time (Table 1)
CHI = 2.0  # mean-reversion speed of the basis, 1/time (Table 1)
M = 0.01  # uncrowded long-run basis level (Table 1)
C = 0.02  # basis volatility, per sqrt(time) (Table 1)
Q = 1.0  # funding-rate coefficient (Table 1)
R = 0.04  # staking yield, 1/time (Table 1)
MU = 1e-4  # permanent price-impact coefficient (Table 1)
LAM = 5e-4  # temporary price-impact coefficient lambda (Table 1)
PHI = 0.1  # tracking penalty (Table 1)
BETA = 5e-5  # crowding coefficient, basis per unit of position (Table 1)
NU = 1.0  # natural drift of the target position, units/time (Table 1)
DELTA = 0.5  # flow-feedback sensitivity of the target to the basis (Table 1)
SIGMA = 5.0  # volatility of the target position, units per sqrt(time) (Table 1)
ETA = 0.0  # correlation of the Brownian motions W and B (Table 1)

# ---------------------------------------------------------------------------
# Experiment 1: coefficient system (paper Proposition 2 and Remark 3)
# ---------------------------------------------------------------------------
SOLVER_XTOL = 1e-15  # relative step tolerance of the Newton-type solver (not specified in the paper)
SOLVER_RESIDUAL_TOL = 1e-12  # largest accepted absolute equation residual (not specified in the paper)
INITIAL_ALPHA1 = -0.01  # starting value of alpha_1 for the solver (not specified in the paper)
INITIAL_ALPHA2 = 1.0  # starting value of alpha_2; other unknowns start at zero (not specified in the paper)
MULTISTART_DRAWS = 3000  # number of random starting points used to enumerate real roots (not specified in the paper)
MULTISTART_SEED = 1  # seed of the random starting points (not specified in the paper)
MULTISTART_LOG10_RANGE = 3.0  # starting points are scaled by 10**U(-range, range) (not specified in the paper)
HJB_GRID_D = (-0.1, 0.1)  # basis range of the HJB substitution check (not specified in the paper)
HJB_GRID_N = (0.0, 200.0)  # position range of the HJB substitution check (not specified in the paper)
HJB_GRID_Z = (0.0, 200.0)  # target range of the HJB substitution check (not specified in the paper)
HJB_GRID_POINTS = 21  # grid points per state variable (not specified in the paper)

# Values reported in paper Section 5 and their rounding half-units.
PAPER_GAMMA_N = -14.11  # inventory brake (Section 5)
PAPER_GAMMA_D = 185.90  # basis-chasing coefficient (Section 5)
PAPER_GAMMA_Z = 14.11  # target-tracking coefficient (Section 5)
PAPER_GAMMA_0 = 2.67  # baseline accumulation rate (Section 5)
PAPER_GAMMA_HALF_UNIT = 0.005  # half of the last reported digit of the four coefficients
PAPER_GAMMA_RESIDUAL = 0.002  # residual inventory brake gamma_N + gamma_Z (Section 4)
PAPER_GAMMA_RESIDUAL_HALF_UNIT = 0.0005  # half of the last reported digit

# ---------------------------------------------------------------------------
# Experiment 2: Monte Carlo of the closed-loop system (paper Section 5, Figure 1)
# ---------------------------------------------------------------------------
D0 = 0.01  # initial basis (Section 5)
N0 = 90.0  # initial position, units (Section 5)
Z0 = 100.0  # initial target position, units (Section 5)
X0 = 0.0  # initial wealth (Section 5)
SPOT_PRICE = 1.0  # fixed ETH price S that normalizes the P&L (Figure 1)
HORIZON = 1.0  # simulation horizon, time units (Section 5)
DT = 1e-3  # Euler-Maruyama time step, time units (Section 5)
N_REPLICATIONS = 100  # independent replications of the P&L study (Section 5)
D0_TRANSIENT_CHECK = M - BETA * N0  # start at the crowded level, isolates the initial transient of D (not specified in the paper)
PATH_SEED = 42  # seed of the single path of Figure 1 (not specified in the paper)
REPLICATION_SEED = 2026  # root seed of the replications (not specified in the paper)
GAP_CLOSED_THRESHOLD = 1.0  # |N - Z| below which the initial gap counts as closed, units (not specified in the paper)

PAPER_CROWDED_LEVEL = 0.0055  # m - beta N along the path (Section 5)
PAPER_CROWDED_LEVEL_HALF_UNIT = 0.00005
PAPER_MU_GAMMA_D = 0.019  # permanent-impact dampening mu * gamma_D (Section 5)
PAPER_MU_GAMMA_D_HALF_UNIT = 0.0005
PAPER_PNL_MEAN = 0.046  # mean of X_T / (S N_T) over replications (Section 5)
PAPER_PNL_MEAN_HALF_UNIT = 0.0005
PAPER_PNL_STD = 0.008  # standard deviation of X_T / (S N_T) over replications (Section 5)
PAPER_PNL_STD_HALF_UNIT = 0.0005
PAPER_PNL_FRACTION_POSITIVE = 1.0  # share of replications with positive terminal P&L (Section 5)

# ---------------------------------------------------------------------------
# Experiment 3: stationary distribution (paper Section 5.1, Figure 2)
# ---------------------------------------------------------------------------
ELLIPSE_SIGMA_LEVELS = (1.0, 2.0, 3.0)  # Mahalanobis radii of the shaded ellipses (Figure 2)
ELLIPSE_GRID_POINTS = 601  # grid points per axis of the density contours (not specified in the paper)

PAPER_N_STAR = 40_200.0  # equilibrium position (Section 4)
PAPER_N_STAR_HALF_UNIT = 0.5  # half a unit of the reported integer
PAPER_D_STAR = -2.0  # equilibrium basis (Section 4)
PAPER_EIGENVALUES = (-14.13, -2.00, -2.5e-5)  # eigenvalues of A (Section 5.1)
PAPER_EIGENVALUE_HALF_UNITS = (0.005, 0.005, 0.05e-5)
PAPER_SIGMA_N = 706.93  # stationary standard deviation of N (Section 5.1)
PAPER_SIGMA_D = 0.0367  # stationary standard deviation of D (Section 5.1)
PAPER_SIGMA_Z = 707.28  # stationary standard deviation of Z (Section 5.1)
PAPER_SIGMA_HALF_UNITS = (0.005, 0.00005, 0.005)  # for sigma_N, sigma_D, sigma_Z
PAPER_CORR_ND = -0.962  # Section 5.1
PAPER_CORR_DZ = -0.962  # Section 5.1
PAPER_CORR_NZ = 0.9999991  # Section 5.1
PAPER_CORR_HALF_UNITS = (0.0005, 0.0005, 0.00000005)  # for ND, DZ, NZ
PAPER_SIGMA_E = 1.01  # stationary standard deviation of N - Z (Section 5.1)
PAPER_SIGMA_E_HALF_UNIT = 0.005
PAPER_CORR_ED = 0.36  # correlation of tracking error and basis (Figure 2 caption)
PAPER_CORR_ED_HALF_UNIT = 0.005
PAPER_BETA_SIGMA_N = 0.035  # beta * sigma_N (Section 5.1)
PAPER_BETA_SIGMA_N_HALF_UNIT = 0.0005
PAPER_SIGMA_N_OVER_SIGMA_E = 700.0  # sigma_N / sigma_E (Section 5.1)
PAPER_SIGMA_N_OVER_SIGMA_E_HALF_UNIT = 50.0
PAPER_SLOW_TIME_SCALE = 40_000.0  # 1 / |slowest eigenvalue|, time units (Section 5.1)
PAPER_SLOW_TIME_SCALE_HALF_UNIT = 5_000.0

# ---------------------------------------------------------------------------
# Comparison with the paper (all experiments)
# ---------------------------------------------------------------------------
REPRODUCED_REL_TOL = 0.10  # relative difference up to which a value counts as reproduced
MATERIAL_REL_TOL = 0.50  # relative difference above which a value counts as not reproduced
RESULTS_DIR = "results"  # output directory relative to the repository root
