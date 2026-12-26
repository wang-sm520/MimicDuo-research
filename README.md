# MimicDuo-research

Research codebase and full experimental records for **Unitree G1 differentiable physics (`G1CUDA`)** and **large-scale whole-body motion tracking** (`SymSAPO`, `GSAC`, and `NablaMimic-PT`) benchmarked on **BONES-SEED (129,487 clips / 47.34M frames)** and zero-shot OOD test suites (`LAFAN1`, `Parkour16`, `PHP5`).

## Repository Structure

```text
.
├── csrc/               # Specialized Unitree G1 differentiable CUDA physics & task kernels (fwd + adjoint VJP)
├── g1cuda/             # Python/PyTorch/JAX-FFI bindings and CUDA build system for G1CUDA
├── baker/              # MJCF -> baked binary robot model exporter (baked/*.bin, assets/*.xml)
├── gsac/               # SymSAPO, SymSAPO-v2 (curriculum + clearance), and GSAC (Sobolev FlashSAC) trainers
├── nablamimic_pt/      # Pure PyTorch + CUDA-Graph NablaMimic v0.2.0 implementation on G1CUDA
├── scripts/            # Unified deterministic MuJoCo-Warp evaluator, sim2sim gap eval, & figure/table generators
├── bench/              # Differentiable physics engine benchmarks (RTX 5090 & RTX 6000D) and merged JSON results
├── tests/              # Forward parity, analytical VJP vs. FD, CUDA Graph, and BONES-SEED loader unit tests
├── tables/             # Copy-paste LaTeX tables (paper_tables.tex, partA_engine_tables.tex)
├── results/            # Complete structured evaluation JSONs (129k BONES-SEED, OOD, sim2sim, self-collision, ablations)
└── reports/            # Full research reports (Markdown) and visually-verified figures (reports/figures/)
```

> **Repository Size Hygiene**: Large binary checkpoints (`*.pt`, `*.pkl`), raw training directories (`runs*/`), compiled shared objects (`build/*.so`), motion libraries (`bones_seed_compact.pt`), and verbose `.log` files are excluded via `.gitignore`. All figures in `reports/figures/` are losslessly palette-optimized PNGs.

## Key Experimental Reports

1. **[BONES-SEED 129k Paper Report (Part A Engine + Part B 7-Method × 3-Seed Benchmark)](reports/boneseed_paper_report.md)** — Complete evaluation of `G1CUDA` vs. `NablaEngine` vs. `MuJoCo-Warp`, plus 7-method × 3-seed BONES-SEED (129,487 clips) tracking, zero-shot OOD, paired `G1CUDA → MJWarp` sim2sim gap, and 7-method live self-collision sensitivity control.
2. **[Roofline Wall-Clock Report (PODS vs. SymSAPO vs. GSAC-V6)](reports/roofline_wallclock_report.md)**
3. **[GSAC-V6 5-Paradigm Panorama Report](reports/gsac_v6_panorama_report.md)**
4. **[GSAC-V4 Strict-Fair & Cross-GPU Report](reports/gsac_v4_report.md)**
5. **[GSAC-V3 Roofline Speedup Report](reports/gsac_v3_speedup_report.md)**
6. **[Initial G1CUDA + NablaMimic-PT + GSAC Research Report](reports/research_report.md)**

## Build & Setup Notes

- **Build G1CUDA shared libraries**:
  ```bash
  make   # or python -m g1cuda.build
  ```
- **External assets (not tracked in git)**:
  - Compact BONES-SEED motion library (`bones_seed_compact.pt`) and OOD suites (`parkour16_test.pt`, `php5_test.pt`) follow the Uni-SuperMimic compact format.
  - For SymSAPO-v2 neural self-collision clearance (`--leg-clearance` / `--admissible-cost`), place `leg_gap_net.pt` and `body_gap_net.pt` (Apache-2.0, from `MimicNow/data/g1_description/`) under `data/g1_description/`.
