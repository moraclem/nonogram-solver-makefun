# nonogram-solver-makefun

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Nonogram solver for the [make.fun bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202): solves all 10 puzzles (up to 70×70) inside the 60-second budget.

## How it works

- **Line solving**: exact forward/backward DP per row and column (forced cells, placement counts, fill probabilities) propagated to a fixed point.
- **Loopy belief propagation**: a weighted line DP computes per-cell marginals from the perpendicular line's beliefs, iterated row↔column with a cavity correction (each cell's own message divided out via odds) so beliefs stay calibrated instead of overconfident.
- **Batch decimation**: cells whose combined log-odds exceed a high threshold (|log-odds| ≥ 9) are fixed in batches of up to 100; a flip-one alternative is kept for backtracking.
- **Backtracking search**: iterative DPLL with an explicit stack. Lines with few placements are branched on whole placements, ordered by BP log-odds; otherwise the most certain cell is tried first. Full probing runs periodically.
- **Determinism**: all budgets count work (line solves, nodes, trials), never wall-clock time, so two runs produce byte-identical output.

Run: `node main.ts` (reads `$MAKEFUN_INPUT_DIR` / `$MAKEFUN_OUTPUT_DIR`, defaults `/input` and `/output`).
