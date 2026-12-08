feax batched topology optimization -- 503,475 DOF (136x34x34 HEX8), 100 designs, A100 40GB.
See RESULTS.md for the summary (cases A-F, findings, the feax changes behind them).

1_selfadjoint/                 case D: uniform factorization reused + self_adjoint (879.3 s)
2_factor_reuse/                case B: uniform factorization reused (1662.5 s);
                               CSVs also hold case A (re-factorize every evaluation, stopped
                               after 8 iterations) and a failed attempt
3_two_groups_stopped/          case C: split into 2 groups at CG>100 (stopped after 5 iterations)
4_B1_reuse_self_adjoint/       case E: one design, same method as D (27.2 s)
5_B1_refactor_every_iteration/ case F: one design, factorized every iteration, CG=1 (65.1 s)
all_runs_per_iteration.csv     every case's per-iteration CG counts, timings and compliance
logs/                          stdout of the 100-design runs (XLA scheduler warnings removed)

designs.vtu  final densities, one point field per design (rho_<design>_<angle>deg).
history.csv  one row per iteration; designs.csv one row per design per iteration
             (cg_iters = forward-solve CG iterations).
