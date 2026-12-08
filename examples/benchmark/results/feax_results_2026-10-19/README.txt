feax benchmark results, 2026-10-19 (NVIDIA A100-SXM4-40GB, float64, jax 0.11.0.dev20260716, feax 0.8.0)
Problem: cantilever 8 x 2 x 2, HEX8 structured grid, clamp x = 0 (bench_linear_elasticity.py),
unless noted (early topopt runs used a 100 x 5 x 20 TET4 box).

cudss/   cuDSS (direct solver) results, one CSV per study
  01_linear_direct_all_runs.csv   linear solves, solver=direct. tag:
      direct_vmaprhs_a100_tsarg  single (jit) vs vmap-rhs, batch 10, 47k..1M DOF (1M = OOM)
      direct_batchsweep_a100     vmap-rhs batch 10..500 at 500k DOF (500 = OOM)
      direct_vmaplhs_a100        vmap-lhs batch 10 (254k = OOM)
  02_shared_factor_pcg_all_runs.csv  different K_i, ONE cuDSS factorization of K(mean E) + batched PCG
      shared_factor_a100             B = 10, sigma 0.3, 100k/254k/500k
      shared_factor_a100_b100        B = 100 at 500k (first two rows OOM; third = --case-chunk 10)
      shared_factor_batchsweep_a100  B = 10..400 at 500k, sigma 0.05, chunks of 10
  03_topopt_single_load_direct.csv   GCMMA topopt, direct (topopt_a100 = TET4 box; topopt_a100_large /
                                     topopt_hex8_a100 = HEX8 cantilever)
  04_topopt_multiload_direct.csv     one design, K load cases (vmap-rhs), 500k DOF, K = 1 / 400
  05_topopt_batched_shared_vs_direct_100k.csv  10 independent designs, shared-factor PCG, 100k DOF
  06/07_topopt_batched_oc_*.csv      100 independent designs at 500k DOF, OC, group K0, tol 1e-6.
      summary + per-iteration timing. tag oc_b100_500k_a100 = stopped 20-iteration run (14 iterations
      logged); oc_b100_500k_a100_10it = completed 10-iteration run (total 1970 s + 118 s setup/compile)
  08_topopt_batched_oc_k0compare_100k*.csv  global vs group K0, 100k DOF, B = 100, 10 iterations

raw_csv/           every benchmark CSV as written by the scripts (all solvers, incl. AMG / Krylov)
vtu/               every generated VTU
  out_topopt/            single-load topopt designs (direct / amg)
  out_topopt_multiload/  500k DOF, K = 1 and K = 400 load cases (one design)
  out_topopt_batched/    10 designs at 100k (shared-factor PCG), 100 designs at 500k (OC)
curated_previous/  the CSV/PNG sets prepared earlier in the session (direct_bench_a100, ...)
