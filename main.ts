// Nonogram solver, written from scratch for Make.Fun "Build the best nonogram solver".
//
// Design: exact line DP (forward/backward automaton) gives exact per-line
// marginals and forced cells; loopy belief propagation (sum-product) over the
// row/column factor graph gives cell beliefs; decimation fixes the most
// confident cells (each as its own backtrackable guess, most confident first);
// full probing proves cells exactly when decimation stalls; BP-guided
// backtracking (chronological DFS over single-cell guesses) finishes the rest.
//
// Determinism: no clock, no randomness, no environment-dependent branching.
// Every budget is counted in work (line solves, probes, branch frames).
// Node 22 runs this file directly: plain JavaScript, no dependencies.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const DEBUG = false;

// Tunables (all deterministic work budgets).
const BP_MAX_ITER = 5; // BP sweeps per BP round
const BP_TOL = 4e-3; // stop a BP round when max message change is below this
const BP_DAMP = 0.5; // damping on message updates
const DEC_HIGH = 0.9999; // decimate filled above this belief
const DEC_LOW = 0.0001; // decimate empty below this belief
const PROBE_PER_ROUND = 50; // most-extreme unknown cells probed per round
const PROBE_MAX_LINES = 30; // line solves allowed inside one probe trial
const BATCH_CAP = 100; // max cells decimated in one batch frame
const MAX_LINE_SOLVES = 400000; // safety budget per puzzle
const GLOBAL_MAX_LINE_SOLVES = 500000; // safety budget for the whole set
const MAX_BRANCHES = 100000; // safety budget per puzzle (frames pushed)

function log(...a) {
  if (DEBUG) console.error(...a);
}

// Line solves spent so far across all puzzles of this run. The per-puzzle
// and global work budgets bound the worst-case wall time: a puzzle that
// exhausts its budget is left partial (unknown cells written as '.') so
// the other puzzles still score, instead of the whole run timing out.
let globalLineSolves = 0;

// ---------------------------------------------------------------------------
// Line automaton. A line of length n with clue [l0..lk-1] is a chain of
// states: gap G_b (b blocks finished, between blocks) and in-block states
// I_{b,o} (o cells of block b placed). A line may end right after the last
// block (state I_{k-1,l_{k-1}} is accepting) or in the final gap (G_k).
// State index: G_b = b + pref[b], I_{b,o} = G_b + o.
function buildLine(clue, n) {
  const k = clue.length;
  const pref = new Int32Array(k + 1);
  for (let b = 0; b < k; b++) pref[b + 1] = pref[b] + clue[b];
  const S = k + 1 + pref[k];
  const succF = new Int32Array(S).fill(-1);
  const succE = new Int32Array(S).fill(-1);
  for (let b = 0; b < k; b++) {
    const g = b + pref[b];
    succE[g] = g; // stay in the gap on empty
    succF[g] = g + 1; // start block b on filled
    for (let o = 1; o < clue[b]; o++) succF[g + o] = g + o + 1; // stay in block
    succE[g + clue[b]] = g + clue[b] + 1; // block done -> next gap on empty
  }
  succE[k + pref[k]] = k + pref[k]; // final gap self-loop on empty
  const accept = new Uint8Array(S);
  accept[k + pref[k]] = 1;
  if (k > 0) accept[k - 1 + pref[k - 1] + clue[k - 1]] = 1;
  return { n, k, S, succF, succE, accept };
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l) => {
    const t = l.trim();
    return t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function clueOfCells(cells, n) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i]) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

// ---------------------------------------------------------------------------
// Solve one puzzle. Returns { grid, solved, stats }.
function solveOne(W, H, rowClues, colClues) {
  const N = W * H;
  const L = H + W;
  const grid = new Int8Array(N).fill(-1); // -1 unknown, 0 empty, 1 filled
  const trail = new Int32Array(N); // assigned cell indices, for undo
  let trailLen = 0;
  let unknown = N;

  const rowLines = rowClues.map((c) => buildLine(c, W));
  const colLines = colClues.map((c) => buildLine(c, H));
  // Last exact completion count (capped) of each line, from the most recent
  // non-probe propagation to a fixed point. Used only to order probes:
  // cells on lines with few completions are the most provable.
  const rowComp = new Float64Array(H).fill(Infinity);
  const colComp = new Float64Array(W).fill(Infinity);
  let maxN = Math.max(W, H);
  let maxS = 0;
  for (const l of rowLines) if (l.S > maxS) maxS = l.S;
  for (const l of colLines) if (l.S > maxS) maxS = l.S;
  const stride = maxS;
  const fwd = new Float64Array((maxN + 1) * stride);
  const bwd = new Float64Array((maxN + 1) * stride);
  const wF = new Float64Array(maxN);
  const wE = new Float64Array(maxN);
  const cells = new Int8Array(maxN);
  const prior = new Float64Array(maxN);
  const marg = new Float64Array(maxN);

  const queue = new Int32Array(4 * N + 2 * L + 16);
  let qHead = 0;
  let qTail = 0;
  const inQ = new Uint8Array(L);

  const msgR = new Float64Array(N).fill(0.5); // row factor -> cell message
  const msgC = new Float64Array(N).fill(0.5); // column factor -> cell message
  const belief = new Float64Array(N).fill(0.5);
  // Probe stamping: a cell probed inconclusively is not re-probed until the
  // grid changes significantly (new batch, backtrack, or probe forces).
  const probeStamp = new Int32Array(N);
  let probeVersion = 1;
  // BP beliefs are cached and refreshed only when they go stale: after a
  // backtrack, or after more than BP_STALE_AFTER assignments since the last
  // BP round. Probe/branch ordering tolerates slightly stale beliefs, and
  // this saves most BP rounds.
  const BP_STALE_AFTER = 200;
  let sinceBP = 0;
  let bpStale = true;
  // Decimation is adaptive: BP beliefs are usually right, and decimating
  // them is very fast, but on some puzzles BP is overconfident and a wrong
  // decimation batch poisons the search. The first time a decimation batch
  // is undone by backtracking, decimation is switched off for the rest of
  // the puzzle and the exact machinery (probing + BP-guided branching)
  // takes over, which is slower but never thrashes.
  let decimationOn = true;

  // Guess frames. A 'branch' guesses one cell (with a flip alternative).
  // A 'batch' decimates many cells at once under one frame: if it leads to
  // a contradiction, the whole batch is undone in one pop and the search
  // branches on the batch's most confident cell instead, so one wrong cell
  // in a batch costs O(batch) conversions, not O(2^batch) flips.
  // Every frame's pre-state is a propagation fixed point, so undo is sound.
  const stack = []; // { kind, mark, cell, val, flipped, cells, vals }

  let lineSolves = 0;
  let overBudget = false;
  let inProbe = false; // true while a probe trial propagates
  const st = {
    lineSolves: 0,
    branches: 0,
    probes: 0,
    probeTrials: 0,
    bpRounds: 0,
    bpIters: 0,
    decimated: 0,
    forcedByProbe: 0,
    backtracks: 0,
    decOff: false,
    solved: false,
    aborted: false,
    unknownLeft: N,
  };

  // Line DP with exact forward/backward passes. `cells` holds the line's
  // known values (-1/0/1); when usePrior is true, `prior` holds the
  // per-cell filled probability from the other direction's messages
  // (known cells override the prior). Fills `marg` and returns the total
  // completion weight (0 = contradiction).
  function lineSolve(line, usePrior) {
    const n = line.n;
    const S = line.S;
    const succF = line.succF;
    const succE = line.succE;
    const accept = line.accept;
    for (let i = 0; i < n; i++) {
      const c = cells[i];
      if (c === 1) {
        wF[i] = 1;
        wE[i] = 0;
      } else if (c === 0) {
        wF[i] = 0;
        wE[i] = 1;
      } else if (usePrior) {
        let p = prior[i];
        if (p < 0.01) p = 0.01;
        else if (p > 0.99) p = 0.99;
        wF[i] = p;
        wE[i] = 1 - p;
      } else {
        wF[i] = 1;
        wE[i] = 1;
      }
    }
    fwd.fill(0, 0, (n + 1) * stride);
    fwd[0] = 1;
    for (let i = 0; i < n; i++) {
      const fr = i * stride;
      const nr = (i + 1) * stride;
      const a = wF[i];
      const b = wE[i];
      for (let s = 0; s < S; s++) {
        const v = fwd[fr + s];
        if (v === 0) continue;
        const sf = succF[s];
        if (sf >= 0 && a > 0) fwd[nr + sf] += v * a;
        const se = succE[s];
        if (se >= 0 && b > 0) fwd[nr + se] += v * b;
      }
    }
    let total = 0;
    const lr = n * stride;
    for (let s = 0; s < S; s++) if (accept[s]) total += fwd[lr + s];
    lineSolves++;
    globalLineSolves++;
    if (lineSolves > MAX_LINE_SOLVES || globalLineSolves > GLOBAL_MAX_LINE_SOLVES) overBudget = true;
    if (!(total > 0) || !isFinite(total)) return 0;
    bwd.fill(0, 0, (n + 1) * stride);
    for (let s = 0; s < S; s++) if (accept[s]) bwd[lr + s] = 1;
    const inv = 1 / total;
    for (let i = n - 1; i >= 0; i--) {
      const br = i * stride;
      const nr = (i + 1) * stride;
      const a = wF[i];
      const b = wE[i];
      for (let s = 0; s < S; s++) {
        // States unreachable in the forward pass contribute nothing:
        // any use of bwd[i][s] traces back to a marginal term that needs
        // fwd[i][s] > 0. (bwd was zero-filled above, so skipping leaves 0.)
        if (fwd[br + s] === 0) continue;
        let acc = 0;
        const sf = succF[s];
        if (sf >= 0 && a > 0) acc += a * bwd[nr + sf];
        const se = succE[s];
        if (se >= 0 && b > 0) acc += b * bwd[nr + se];
        bwd[br + s] = acc;
      }
      // Marginal for cell i, fused into the backward pass: fwd[i] and
      // bwd[i+1] are both known here.
      let num = 0;
      if (a > 0) {
        for (let s = 0; s < S; s++) {
          const sf = succF[s];
          if (sf < 0) continue;
          const v = fwd[br + s];
          if (v === 0) continue;
          num += v * a * bwd[nr + sf];
        }
      }
      marg[i] = num * inv;
    }
    return total;
  }

  function enqueue(lid) {
    if (!inQ[lid]) {
      inQ[lid] = 1;
      queue[qTail++] = lid;
    }
  }

  function clearQueue() {
    qHead = 0;
    qTail = 0;
    inQ.fill(0);
  }

  function setCell(c, v) {
    grid[c] = v;
    trail[trailLen++] = c;
    unknown--;
    sinceBP++;
    if (sinceBP > BP_STALE_AFTER) bpStale = true;
    enqueue(Math.floor(c / W));
    enqueue(H + (c % W));
  }

  // Undo to a trail mark. The state at any frame mark is a propagation
  // fixed point, so the queue can be cleared safely.
  function undoTo(mark) {
    while (trailLen > mark) {
      trailLen--;
      grid[trail[trailLen]] = -1;
      unknown++;
    }
    clearQueue();
  }

  // Propagate exact line deductions to a fixed point.
  // Returns 1 = fixed point reached, 0 = contradiction, -1 = work limit hit.
  function propagate(limit) {
    const start = lineSolves;
    while (qHead < qTail) {
      if (lineSolves - start >= limit || overBudget) return -1;
      const lid = queue[qHead++];
      inQ[lid] = 0;
      const isRow = lid < H;
      const li = isRow ? lid : lid - H;
      const line = isRow ? rowLines[li] : colLines[li];
      const n = line.n;
      if (isRow) {
        const base = li * W;
        for (let x = 0; x < n; x++) cells[x] = grid[base + x];
      } else {
        for (let y = 0; y < n; y++) cells[y] = grid[y * W + li];
      }
      const total = lineSolve(line, false);
      if (!inProbe) {
        const capped = total > 1e9 ? 1e9 : total;
        if (isRow) rowComp[li] = capped;
        else colComp[li] = capped;
      }
      if (total === 0) return 0;
      for (let i = 0; i < n; i++) {
        const m = marg[i];
        let v = -1;
        if (m >= 1 - 1e-9) v = 1;
        else if (m <= 1e-9) v = 0;
        else continue;
        const c = isRow ? li * W + i : i * W + li;
        if (grid[c] === -1) setCell(c, v);
        else if (grid[c] !== v) return 0;
      }
    }
    return 1;
  }

  // Loopy belief propagation (sum-product) with damping. The message a line
  // factor sends to a cell is the line DP marginal with the other
  // direction's messages as priors, divided by the cell's own prior
  // (extrinsic message). Belief = normalised product of both messages.
  function runBP() {
    st.bpRounds++;
    for (let it = 0; it < BP_MAX_ITER; it++) {
      if (overBudget) return;
      let maxCh = 0;
      for (let y = 0; y < H; y++) {
        const line = rowLines[y];
        const base = y * W;
        let hasUnknown = false;
        for (let x = 0; x < W; x++) {
          cells[x] = grid[base + x];
          prior[x] = msgC[base + x];
          if (cells[x] === -1) hasUnknown = true;
        }
        if (!hasUnknown) {
          for (let x = 0; x < W; x++) msgR[base + x] = grid[base + x];
          continue;
        }
        const tot = lineSolve(line, true);
        if (tot === 0 || overBudget) return;
        for (let x = 0; x < W; x++) {
          const c = base + x;
          if (grid[c] !== -1) {
            msgR[c] = grid[c];
            continue;
          }
          let p = prior[x];
          if (p < 0.01) p = 0.01;
          else if (p > 0.99) p = 0.99;
          let m = marg[x];
          if (m < 1e-9) m = 1e-9;
          else if (m > 1 - 1e-9) m = 1 - 1e-9;
          const a = m / p;
          const b = (1 - m) / (1 - p);
          let nm = a / (a + b);
          const old = msgR[c];
          nm = old + BP_DAMP * (nm - old);
          if (nm < 0.001) nm = 0.001;
          else if (nm > 0.999) nm = 0.999;
          const ch = nm > old ? nm - old : old - nm;
          if (ch > maxCh) maxCh = ch;
          msgR[c] = nm;
        }
      }
      for (let x = 0; x < W; x++) {
        const line = colLines[x];
        let hasUnknown = false;
        for (let y = 0; y < H; y++) {
          cells[y] = grid[y * W + x];
          prior[y] = msgR[y * W + x];
          if (cells[y] === -1) hasUnknown = true;
        }
        if (!hasUnknown) {
          for (let y = 0; y < H; y++) msgC[y * W + x] = grid[y * W + x];
          continue;
        }
        const tot = lineSolve(line, true);
        if (tot === 0 || overBudget) return;
        for (let y = 0; y < H; y++) {
          const c = y * W + x;
          if (grid[c] !== -1) {
            msgC[c] = grid[c];
            continue;
          }
          let p = prior[y];
          if (p < 0.01) p = 0.01;
          else if (p > 0.99) p = 0.99;
          let m = marg[y];
          if (m < 1e-9) m = 1e-9;
          else if (m > 1 - 1e-9) m = 1 - 1e-9;
          const a = m / p;
          const b = (1 - m) / (1 - p);
          let nm = a / (a + b);
          const old = msgC[c];
          nm = old + BP_DAMP * (nm - old);
          if (nm < 0.001) nm = 0.001;
          else if (nm > 0.999) nm = 0.999;
          const ch = nm > old ? nm - old : old - nm;
          if (ch > maxCh) maxCh = ch;
          msgC[c] = nm;
        }
      }
      st.bpIters++;
      if (maxCh < BP_TOL) break;
    }
    for (let c = 0; c < N; c++) {
      if (grid[c] !== -1) belief[c] = grid[c];
      else {
        const a = msgR[c] * msgC[c];
        const b = (1 - msgR[c]) * (1 - msgC[c]);
        belief[c] = a / (a + b);
      }
    }
    bpStale = false;
    sinceBP = 0;
  }

  function pushFrame(c, v) {
    stack.push({ kind: 0, mark: trailLen, cell: c, val: v, flipped: false });
    setCell(c, v);
    st.branches++;
  }

  function pushBatch(cellsArr, valsArr) {
    probeVersion++;
    stack.push({ kind: 1, mark: trailLen, cells: cellsArr, vals: valsArr });
    for (let i = 0; i < cellsArr.length; i++) setCell(cellsArr[i], valsArr[i]);
    st.branches++;
    st.decimated += cellsArr.length;
  }

  function backtrack() {
    let did = false;
    while (stack.length > 0) {
      const f = stack.pop();
      undoTo(f.mark);
      if (f.kind === 0) {
        if (!f.flipped) {
          f.flipped = true;
          stack.push(f);
          setCell(f.cell, 1 - f.val);
          probeVersion++;
          did = true;
          break;
        }
      } else {
        // Batch failed: BP was overconfident somewhere in it. Switch
        // decimation off for the rest of this puzzle, and branch on the
        // batch's most confident cell (cells[0]) with its likely value;
        // the rest get decided by probing / branching from now on.
        decimationOn = false;
        st.decOff = true;
        const c = f.cells[0];
        const v = f.vals[0];
        stack.push({ kind: 0, mark: trailLen, cell: c, val: v, flipped: false });
        setCell(c, v);
        st.branches++;
        probeVersion++;
        did = true;
        break;
      }
    }
    // The grid reverted to an older state: cached BP beliefs are stale.
    if (did) bpStale = true;
    return did;
  }

  // Try one value for one cell under propagation. Returns 1 = consistent,
  // 0 = contradiction, -1 = probe work limit hit (inconclusive).
  function tryValue(c, v) {
    const mark = trailLen;
    setCell(c, v);
    st.probeTrials++;
    inProbe = true;
    const r = propagate(PROBE_MAX_LINES);
    inProbe = false;
    undoTo(mark);
    return r;
  }

  // Probe the most extreme (by BP belief) unknown cells: a value whose
  // trial contradicts proves the other value. Returns 1 if at least one
  // cell was proven, 0 if the current state is unsatisfiable, -1 if
  // nothing was proven.
  function probeRound() {
    const order = [];
    for (let c = 0; c < N; c++) {
      if (grid[c] === -1) order.push(c);
    }
    order.sort((a, b) => {
      const ka = Math.min(rowComp[Math.floor(a / W)], colComp[a % W]);
      const kb = Math.min(rowComp[Math.floor(b / W)], colComp[b % W]);
      if (ka !== kb) return ka - kb;
      const da = Math.abs(belief[a] - 0.5);
      const db = Math.abs(belief[b] - 0.5);
      if (db !== da) return db - da;
      return a - b;
    });
    const forced = [];
    const take = Math.min(PROBE_PER_ROUND, order.length);
    for (let i = 0; i < take; i++) {
      if (overBudget) break;
      const c = order[i];
      if (grid[c] !== -1 || probeStamp[c] === probeVersion) continue;
      probeStamp[c] = probeVersion;
      st.probes++;
      const r0 = tryValue(c, 0);
      const r1 = r0 === 0 ? 1 : tryValue(c, 1);
      // r0 === 0 means "0 contradicts" (already proven 1); r1 is then skipped.
      if (r0 === 0 && r1 === 0) return 0;
      if (r0 === 0) {
        forced.push([c, 1]);
      } else if (r1 === 0) {
        forced.push([c, 0]);
      }
      // Enough proven cells: apply them now instead of probing more.
      if (forced.length >= 8) break;
    }
    if (forced.length === 0) return -1;
    probeVersion++;
    for (const [c, v] of forced) {
      if (grid[c] === -1) {
        setCell(c, v);
        st.forcedByProbe++;
      }
    }
    return 1;
  }

  function verifyGrid() {
    const line = new Int8Array(maxN);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
      if (!sameClue(clueOfCells(line, W), rowClues[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
      if (!sameClue(clueOfCells(line, H), colClues[x])) return false;
    }
    return true;
  }

  for (let l = 0; l < L; l++) enqueue(l);

  while (true) {
    if (overBudget || st.branches > MAX_BRANCHES) {
      st.aborted = true;
      break;
    }
    const pr = propagate(Infinity);
    if (pr === 0) {
      st.backtracks++;
      if (!backtrack()) break;
      continue;
    }
    if (pr === -1) {
      st.aborted = true;
      break;
    }
    if (unknown === 0) {
      st.solved = verifyGrid();
      break;
    }

    if (bpStale) runBP();
    if (overBudget) {
      st.aborted = true;
      break;
    }
    if (decimationOn) {
      const cands = [];
      for (let c = 0; c < N; c++) {
        if (grid[c] !== -1) continue;
        const b = belief[c];
        if (b >= DEC_HIGH || b <= DEC_LOW) cands.push(c);
      }
      if (cands.length > 0) {
        cands.sort((a, b) => {
          const da = Math.abs(belief[a] - 0.5);
          const db = Math.abs(belief[b] - 0.5);
          if (db !== da) return db - da;
          return a - b;
        });
        const take = Math.min(BATCH_CAP, cands.length);
        const bc = cands.slice(0, take);
        const bv = bc.map((c) => (belief[c] >= 0.5 ? 1 : 0));
        pushBatch(bc, bv);
        continue;
      }
    }

    const prb = probeRound();
    if (prb === 0) {
      st.backtracks++;
      if (!backtrack()) break;
      continue;
    }
    if (prb === 1) continue;
    if (overBudget) {
      st.aborted = true;
      break;
    }

    // Branch on the unknown cell whose BP belief is most extreme.
    let best = -1;
    let bestD = -1;
    for (let c = 0; c < N; c++) {
      if (grid[c] === -1) {
        const d = Math.abs(belief[c] - 0.5);
        if (d > bestD) {
          bestD = d;
          best = c;
        }
      }
    }
    if (best < 0) break;
    pushFrame(best, belief[best] >= 0.5 ? 1 : 0);
  }

  st.lineSolves = lineSolves;
  st.unknownLeft = unknown;
  return { grid, st };
}

// ---------------------------------------------------------------------------
// Driver: solve every puzzle in the input dir, always writing a well-formed
// solution file (unknown cells written as '.').
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  let puzzle;
  try {
    puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  } catch {
    continue;
  }
  const { width, height, rows, cols } = puzzle;
  const { grid, st } = solveOne(width, height, rows, cols);
  const lines = [];
  for (let y = 0; y < height; y++) {
    let s = '';
    for (let x = 0; x < width; x++) s += grid[y * width + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  log(
    `${id} ${width}x${height} solved=${st.solved} aborted=${st.aborted} ` +
      `unknownLeft=${st.unknownLeft} lineSolves=${st.lineSolves} ` +
      `branches=${st.branches} probes=${st.probes} probeTrials=${st.probeTrials} ` +
      `bpRounds=${st.bpRounds} bpIters=${st.bpIters} decimated=${st.decimated} ` +
      `forcedByProbe=${st.forcedByProbe} backtracks=${st.backtracks} ` +
      `decOff=${st.decOff}`,
  );
}
