[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/blacksky2301/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/blacksky2301/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram Solver — Belief Propagation + Decimation

Entry for [nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202)
on [make.fun](https://make.fun/bounty/nonogram-solver-01-run-20261202): a single-file
TypeScript program (`main.ts`, Node 22, no dependencies) that solves a set of 10
nonogram puzzles in one run.

Practice set result (kit's `grade-local`, real scorer): **1,000,000 / 1,000,000**
— every puzzle i001–i010 solved, `passed=1`, `answered=10/10`, in 8.4 s / 8.0 s
of the 60 s wall budget, byte-identical across the two runs.

## Algorithm

- **Exact line DP.** Each row/column is an automaton (gap + in-block state);
  forward/backward DP over the fixed cells gives the exact marginal of every
  cell in the line and the number of completions (capped at 1e9 for ordering).
  A line may end right after its last block.
- **Loopy belief propagation (sum-product).** Variables are cells, factors are
  the row/column clues. A line-to-cell message is the line DP marginal with
  the other direction's message as prior, divided by the cell's own prior
  (extrinsic message); a cell's belief is the normalised product of its two
  messages. Damping 0.5, at most 5 sweeps per round, stop when the max change
  is below 4e-3.
- **Decimation.** After BP, cells with belief ≥ 0.9999 (filled) or ≤ 0.0001
  (empty) are fixed in batches of at most 100, most confident first, each
  batch being one backtrack frame. A contradicted batch is undone in one pop.
- **Adaptive decimation-off.** The first time a batch is undone by backtrack
  (BP was overconfident somewhere in it), decimation switches off for the
  rest of that puzzle and the solver continues with probing + branching —
  slower, but it never thrashes.
- **Full probing.** When no cell is confident enough to decimate: probe up to
  50 unknown cells per round, ordered by the fewest completions of their row
  or column, then by |belief − 0.5|; both values are tried through
  propagation (cap 30 line solves per try) and a contradiction proves the
  other value. Stops early once 8 cells are forced.
- **Backtracking (BP-guided DFS).** Branch on the unknown cell whose belief
  is furthest from 0.5, most likely value first; explicit stack with a trail
  undo (cells only go unknown → known, so undo is exact). All budgets count
  work (line solves, frames), never wall time — no clock, no randomness, so
  two runs produce identical bytes.
- **Independent verification.** A complete grid has its clues recomputed from
  the grid and checked before it is written; every puzzle always gets a
  well-formed output file (unknown cells written as `.`) so `passed=1`.

## Why the big puzzles solve

- i007 (61×66): BP converges in 10 rounds; decimation fixes 757 cells with
  0 backtracks.
- i008 (60×67, the hardest): BP runs 116 rounds; decimation fixes 661 cells
  then switches off after the first bad batch; probing forces 437 more cells
  and branching with 142 backtracks clears the ambiguous core.
- i009 (65×69): BP 21 rounds, decimation 933 cells, 0 backtracks.
- i010 (65×68): BP 22 rounds, decimation 1,020 cells, 0 backtracks.

## Run it

```
node main.ts
```

Reads puzzles from `MAKEFUN_INPUT_DIR` (default `/input`), writes
`solution.txt` files to `MAKEFUN_OUTPUT_DIR` (default `/output`).

## License

MIT (see LICENSE).
