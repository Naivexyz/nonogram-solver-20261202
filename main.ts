// Nonogram solver — written from scratch for make.fun's
// "Build the best nonogram solver, 2 December 2026" bounty.
//
// Method: exact line solving by dynamic programming (forward/backward
// feasibility tables over each line's clue blocks and the cells already
// known), run to a fixed point over all rows and columns with a worklist so
// only lines touched by a new cell are re-analysed. When propagation stalls,
// single-cell probing (try a cell filled and empty; if one side contradicts,
// the other is forced) cracks the puzzle further, and only then does the
// solver branch — on the placements of the line with the fewest remaining,
// or on one cell of the most constrained line. All budgets count work
// (search nodes, probe trials), never wall-clock time, so two runs write
// byte-identical output. No randomness, no Date, no network, no dependencies.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", then one clue line per
//         row, then one per column; a clue of "0" means no blocks)
// Output: /output/<id>/solution.txt, one line per row of '#' / '.'.
// Env overrides (local testing): MAKEFUN_INPUT_DIR, MAKEFUN_OUTPUT_DIR.
// NONO_DEBUG=1 prints per-puzzle size, solved flag, nodes and probe trials.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.NONO_DEBUG === '1';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// How many placements a line may have before we stop enumerating it and
// branch on a single cell instead.
const ENUM_LIMIT = 64;
// Search nodes (recursive branch calls) allowed per puzzle.
const NODE_BUDGET = Number(process.env.NONO_NODES ?? 300);
// Probe trials (one cell tried one way, with propagation) allowed per puzzle
// in the DFS probe. Full probing has its own, larger budget below: it is
// the step that settles i005-class puzzles, while the DFS probe is only a
// minor aid and must not burn the wall on puzzles it cannot crack.
const TRIAL_BUDGET = Number(process.env.NONO_TRIALS ?? 1500);
const FULL_PROBE_BUDGET = Number(process.env.NONO_FTRIALS ?? 30000);
// Probe only while the search depth is at most this (deeper nodes rely on
// branching alone: probing there rarely pays for its trials).
const PROBE_DEPTH = Number(process.env.NONO_PROBE_DEPTH ?? 1000000);

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// Shared line precomputation: which cells may be filled / empty, and prefix
// sums of fillable cells for O(1) "block fits here" tests.
function linePrep(cells: Int8Array): {
  canFill: Uint8Array;
  canEmpty: Uint8Array;
  pref: Int32Array;
} {
  const n = cells.length;
  const canFill = new Uint8Array(n);
  const canEmpty = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    canFill[i] = cells[i] === EMPTY ? 0 : 1;
    canEmpty[i] = cells[i] === FILLED ? 0 : 1;
  }
  const pref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + canFill[i];
  return { canFill, canEmpty, pref };
}

interface LineInfo {
  feasible: boolean;
  // forced[i]: 0 undecided, 1 must be filled, 2 must be empty
  forced: Int8Array;
}

// Analyse one line: clue blocks against known cells (0 unknown, 1 filled,
// 2 empty). Forward/backward DP gives feasibility and every forced cell,
// without enumerating placements.
function analyzeLine(clue: number[], cells: Int8Array): LineInfo {
  const n = cells.length;
  const k = clue.length;
  const forced = new Int8Array(n);
  const { canFill, canEmpty, pref } = linePrep(cells);
  const blockFits = (s: number, e: number): boolean => pref[e]! - pref[s]! === e - s;
  const stride = k + 1;
  // fwd[i][j]: first j blocks placeable in cells [0, i).
  const fwd = new Uint8Array((n + 1) * stride);
  fwd[0] = 1;
  for (let i = 1; i <= n; i++) {
    fwd[i * stride] = fwd[(i - 1) * stride]! && canEmpty[i - 1] ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let ok = 0;
      if (canEmpty[i - 1] && fwd[(i - 1) * stride + j]) ok = 1;
      const b = clue[j - 1]!;
      const s = i - b;
      if (s >= 0 && blockFits(s, i)) {
        if (s === 0 ? j === 1 : fwd[(s - 1) * stride + j - 1] && canEmpty[s - 1]) ok = 1;
      }
      fwd[i * stride + j] = ok;
    }
  }
  // bwd[i][j]: blocks j..k-1 placeable in cells [i, n).
  const bwd = new Uint8Array((n + 1) * stride);
  bwd[n * stride + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    bwd[i * stride + k] = bwd[(i + 1) * stride + k]! && canEmpty[i] ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      let ok = 0;
      if (canEmpty[i] && bwd[(i + 1) * stride + j]) ok = 1;
      const b = clue[j]!;
      const e = i + b;
      if (e <= n && blockFits(i, e)) {
        if (e === n ? j + 1 === k : canEmpty[e] && bwd[(e + 1) * stride + j + 1]) ok = 1;
      }
      bwd[i * stride + j] = ok;
    }
  }

  const feasible = fwd[n * stride + k] === 1;
  if (!feasible) return { feasible, forced };

  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue; // known cells need no forcing
    let emptyOk = false;
    for (let j = 0; j <= k; j++) {
      if (fwd[i * stride + j] && bwd[(i + 1) * stride + j]) {
        emptyOk = true;
        break;
      }
    }
    if (!emptyOk) {
      forced[i] = FILLED;
      continue;
    }
    let fillOk = false;
    for (let j = 0; j < k; j++) {
      const b = clue[j]!;
      const sMin = Math.max(0, i - b + 1);
      const sMax = Math.min(i, n - b);
      for (let s = sMin; s <= sMax; s++) {
        if (!blockFits(s, s + b)) continue;
        if (s === 0 ? j !== 0 : !(fwd[(s - 1) * stride + j] && canEmpty[s - 1])) continue;
        const e = s + b;
        if (e === n ? j + 1 !== k : !(canEmpty[e] && bwd[(e + 1) * stride + j + 1])) continue;
        fillOk = true;
        break;
      }
      if (fillOk) break;
    }
    if (!fillOk) forced[i] = EMPTY;
  }
  return { feasible, forced };
}

// Number of placements of a line consistent with its known cells, capped at
// cap+1. Uses only the forward DP, so it is cheaper than analyzeLine.
function countPlacements(clue: number[], cells: Int8Array, cap: number): number {
  const n = cells.length;
  const k = clue.length;
  const { canFill, canEmpty, pref } = linePrep(cells);
  const blockFits = (s: number, e: number): boolean => pref[e]! - pref[s]! === e - s;
  const stride = k + 1;
  const cnt = new Int32Array((n + 1) * stride);
  cnt[0] = 1;
  const add = (a: number, b: number): number => {
    const s = a + b;
    return s > cap ? cap + 1 : s;
  };
  for (let i = 1; i <= n; i++) {
    cnt[i * stride] = canEmpty[i - 1] ? cnt[(i - 1) * stride]! : 0;
    for (let j = 1; j <= k; j++) {
      let v = canEmpty[i - 1] ? cnt[(i - 1) * stride + j]! : 0;
      const b = clue[j - 1]!;
      const s = i - b;
      if (s >= 0 && blockFits(s, i)) {
        if (s === 0) {
          if (j === 1) v = add(v, 1);
        } else if (canEmpty[s - 1]) {
          // First j-1 blocks must fit in cells [0, s-1); that count is what
          // the forward table holds for a placement ending before the gap.
          v = add(v, countPrefix(cnt, stride, s - 1, j - 1, canEmpty, s - 1));
        }
      }
      cnt[i * stride + j] = v;
    }
  }
  return cnt[n * stride + k]!;
}

// Helper: number of ways to place the first j blocks in the first i cells,
// i.e. cnt[i][j] — but a block ending exactly at i-1 with a separator before
// it is already what cnt records, so this is just the table lookup. Kept as
// a function so the recurrence above reads the same as the fwd table.
function countPrefix(
  cnt: Int32Array,
  stride: number,
  i: number,
  j: number,
  _canEmpty: Uint8Array,
  _s: number,
): number {
  return cnt[i * stride + j]!;
}

// Fraction of placements (of one line, given its known cells) that fill each
// cell, from forward/backward placement counts. Used only to order
// branching: the cell closest to 0.5 splits the search most evenly.
// Counts are doubles (no cap): the largest counts here are ~1e20, far below
// double range, and only ratios matter.
function fillFractions(clue: number[], cells: Int8Array): Float64Array {
  const n = cells.length;
  const k = clue.length;
  const frac = new Float64Array(n);
  const { canFill, canEmpty, pref } = linePrep(cells);
  const blockFits = (s: number, e: number): boolean => pref[e]! - pref[s]! === e - s;
  const stride = k + 1;
  const fwd = new Float64Array((n + 1) * stride);
  fwd[0] = 1;
  for (let i = 1; i <= n; i++) {
    fwd[i * stride] = canEmpty[i - 1] ? fwd[(i - 1) * stride]! : 0;
    for (let j = 1; j <= k; j++) {
      let v = canEmpty[i - 1] ? fwd[(i - 1) * stride + j]! : 0;
      const b = clue[j - 1]!;
      const s = i - b;
      if (s >= 0 && blockFits(s, i)) {
        if (s === 0) {
          if (j === 1) v += 1;
        } else if (canEmpty[s - 1]) {
          v += fwd[(s - 1) * stride + j - 1]!;
        }
      }
      fwd[i * stride + j] = v;
    }
  }
  const bwd = new Float64Array((n + 1) * stride);
  bwd[n * stride + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    bwd[i * stride + k] = canEmpty[i] ? bwd[(i + 1) * stride + k]! : 0;
    for (let j = k - 1; j >= 0; j--) {
      let v = canEmpty[i] ? bwd[(i + 1) * stride + j]! : 0;
      const b = clue[j]!;
      const e = i + b;
      if (e <= n && blockFits(i, e)) {
        if (e === n) {
          if (j + 1 === k) v += 1;
        } else if (canEmpty[e]) {
          v += bwd[(e + 1) * stride + j + 1]!;
        }
      }
      bwd[i * stride + j] = v;
    }
  }
  const total = fwd[n * stride + k]!;
  if (total <= 0) return frac;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) {
      frac[i] = cells[i] === FILLED ? 1 : 0;
      continue;
    }
    let ways = 0;
    for (let j = 0; j < k; j++) {
      const b = clue[j]!;
      const sMin = Math.max(0, i - b + 1);
      const sMax = Math.min(i, n - b);
      for (let s = sMin; s <= sMax; s++) {
        if (!blockFits(s, s + b)) continue;
        const pre = s === 0 ? (j === 0 ? 1 : 0) : canEmpty[s - 1] ? fwd[(s - 1) * stride + j]! : 0;
        if (pre === 0) continue;
        const e = s + b;
        const suf = e === n ? (j + 1 === k ? 1 : 0) : canEmpty[e] ? bwd[(e + 1) * stride + j + 1]! : 0;
        ways += pre * suf;
      }
    }
    frac[i] = ways / total;
  }
  return frac;
}
function enumPlacements(clue: number[], cells: Int8Array): Int8Array[] {
  const n = cells.length;
  const k = clue.length;
  const { canFill, canEmpty, pref } = linePrep(cells);
  const blockFits = (s: number, e: number): boolean => pref[e]! - pref[s]! === e - s;
  const minTail = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) minTail[j] = minTail[j + 1]! + clue[j]! + 1;
  const out: Int8Array[] = [];
  const line = new Int8Array(n);
  const rec = (j: number, pos: number): void => {
    if (j === k) {
      for (let i = pos; i < n; i++) {
        if (!canEmpty[i]) return;
        line[i] = EMPTY;
      }
      out.push(Int8Array.from(line));
      return;
    }
    const b = clue[j]!;
    const last = n - (minTail[j]! - 1);
    for (let s = pos; s <= last; s++) {
      let gapOk = true;
      for (let i = pos; i < s; i++) {
        if (!canEmpty[i]) {
          gapOk = false;
          break;
        }
      }
      if (!gapOk) break; // further starts only extend the unfillable gap
      if (!blockFits(s, s + b)) continue;
      for (let i = pos; i < s; i++) line[i] = EMPTY;
      for (let i = s; i < s + b; i++) line[i] = FILLED;
      // The cell right after the block is the mandatory separator: it must
      // be empty, and the next block starts after it. (Without this the
      // separator was never assigned, and placements that need it were lost.)
      if (s + b < n) {
        if (!canEmpty[s + b]) continue;
        line[s + b] = EMPTY;
      }
      rec(j + 1, s + b + 1);
    }
  };
  rec(0, 0);
  return out;
}

// Propagate line solving over rows and columns until nothing changes.
// Worklist: a line is re-analysed only after one of its cells changed, so a
// single-cell trial re-checks just its row and column to start.
// seedR/seedC (>= 0): only that row and column start dirty (trial mode);
// otherwise every line starts dirty. Returns false on contradiction.
function propagate(grid: Int8Array, p: Puzzle, seedR = -1, seedC = -1): boolean {
  const { width: W, height: H } = p;
  const dirtyR = new Uint8Array(H);
  const dirtyC = new Uint8Array(W);
  if (seedR < 0 && seedC < 0) {
    dirtyR.fill(1);
    dirtyC.fill(1);
  } else {
    if (seedR >= 0) dirtyR[seedR] = 1;
    if (seedC >= 0) dirtyC[seedC] = 1;
  }
  const rowCells = new Int8Array(W);
  const colCells = new Int8Array(H);
  for (;;) {
    let anyDirty = false;
    for (let y = 0; y < H; y++) {
      if (!dirtyR[y]) continue;
      dirtyR[y] = 0;
      for (let x = 0; x < W; x++) rowCells[x] = grid[y * W + x]!;
      const info = analyzeLine(p.rows[y]!, rowCells);
      if (!info.feasible) {
        if (process.env.NONO_DEBUG === '2') process.stderr.write(`infeasible row ${y} clue=[${p.rows[y]!.join(',')}]\n`);
        return false;
      }
      for (let x = 0; x < W; x++) {
        if (info.forced[x] !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = info.forced[x]!;
          dirtyC[x] = 1;
          anyDirty = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!dirtyC[x]) continue;
      dirtyC[x] = 0;
      for (let y = 0; y < H; y++) colCells[y] = grid[y * W + x]!;
      const info = analyzeLine(p.cols[x]!, colCells);
      if (!info.feasible) {
        if (process.env.NONO_DEBUG === '2') process.stderr.write(`infeasible col ${x} clue=[${p.cols[x]!.join(',')}]\n`);
        return false;
      }
      for (let y = 0; y < H; y++) {
        if (info.forced[y] !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = info.forced[y]!;
          dirtyR[y] = 1;
          anyDirty = true;
        }
      }
    }
    if (!anyDirty) {
      // No cell changed this pass; check nothing is left dirty (a line
      // dirtied but already processed above leaves no flag set).
      let left = false;
      for (let y = 0; y < H; y++) if (dirtyR[y]) left = true;
      for (let x = 0; x < W; x++) if (dirtyC[x]) left = true;
      if (!left) return true;
    }
  }
}

function isSolved(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

interface Pick {
  isRow: boolean;
  idx: number;
  cells: Int8Array;
  clue: number[];
  count: number;
}

// Approximate log placement count of a line from its slack (free cells) and
// block count: log C(slack + k, k). Monotone in the true count closely
// enough to order lines by constrainedness, at O(k) with no allocation.
function approxLogCount(clue: number[], n: number): number {
  const k = clue.length;
  let sum = 0;
  for (const b of clue) sum += b;
  const slack = n - sum - (k - 1);
  if (slack < 0) return Number.POSITIVE_INFINITY;
  let v = 0;
  for (let i = 1; i <= k; i++) v += Math.log(slack + i) - Math.log(i);
  return v;
}

// The most constrained line among those that still have unknown cells, or
// null when the grid is fully known. Ordered by approximate log placement
// count; the exact capped count is computed only for the chosen line (it
// decides enumeration vs single-cell branching).
function pickLine(grid: Int8Array, p: Puzzle): Pick | null {
  const { width: W, height: H } = p;
  let bestIsRow = true;
  let bestIdx = -1;
  let bestScore = Number.POSITIVE_INFINITY;
  let bestHasUnknown = false;
  for (let y = 0; y < H; y++) {
    let unknown = false;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        unknown = true;
        break;
      }
    }
    if (!unknown) continue;
    bestHasUnknown = true;
    const s = approxLogCount(p.rows[y]!, W);
    if (s < bestScore) {
      bestScore = s;
      bestIsRow = true;
      bestIdx = y;
    }
  }
  for (let x = 0; x < W; x++) {
    let unknown = false;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        unknown = true;
        break;
      }
    }
    if (!unknown) continue;
    bestHasUnknown = true;
    const s = approxLogCount(p.cols[x]!, H);
    if (s < bestScore) {
      bestScore = s;
      bestIsRow = false;
      bestIdx = x;
    }
  }
  if (!bestHasUnknown || bestIdx < 0) return null;
  const cells = new Int8Array(bestIsRow ? W : H);
  if (bestIsRow) {
    for (let x = 0; x < W; x++) cells[x] = grid[bestIdx * W + x]!;
    const clue = p.rows[bestIdx]!;
    return { isRow: true, idx: bestIdx, cells, clue, count: countPlacements(clue, cells, ENUM_LIMIT + 1) };
  }
  for (let y = 0; y < H; y++) cells[y] = grid[y * W + bestIdx]!;
  const clue = p.cols[bestIdx]!;
  return { isRow: false, idx: bestIdx, cells, clue, count: countPlacements(clue, cells, ENUM_LIMIT + 1) };
}

interface SearchState {
  nodes: number;
  trials: number;
  ftrials: number;
  depth: number;
  // Memoised line fill-fractions, keyed by line identity + known cells.
  // fillFractions is a pure function of (clue, cells), and across search
  // nodes most lines are unchanged, so this turns the per-node fraction
  // recompute into lookups for all but the lines the branch touched.
  fracCache: Map<string, Float64Array>;
  // VSIDS-style activity: bumped for every decision cell on the path when a
  // contradiction is found, so the search focuses on the hard core. Kept
  // across restarts (decayed), which is what makes restarts useful.
  activity: Float64Array;
  actInc: number;
  decisions: number[];
  // Node count at which the current restart ends; solvePuzzle grows it.
  restartAt: number;
  restartRequested: boolean;
}

function cachedFractions(
  st: SearchState,
  isRow: boolean,
  idx: number,
  clue: number[],
  cells: Int8Array,
): Float64Array {
  const key = (isRow ? 'R' : 'C') + idx + ':' + cells.join('');
  const hit = st.fracCache.get(key);
  if (hit) return hit;
  const f = fillFractions(clue, cells);
  if (st.fracCache.size > 500000) st.fracCache.clear();
  st.fracCache.set(key, f);
  return f;
}

// Probe the unknown cells of the most constrained line: try each cell both
// ways with propagation; a side that contradicts forces the other value.
// Returns 'none' (nothing forced), 'forced' (one cell set in grid, at
// row/col), or 'contradiction' (both ways fail: no solution extends grid).
function probe(
  grid: Int8Array,
  p: Puzzle,
  st: SearchState,
): { kind: 'none' } | { kind: 'forced'; row: number; col: number } | { kind: 'contradiction' } {
  const pick = pickLine(grid, p);
  if (pick === null) return { kind: 'none' };
  const { width: W } = p;
  // Positions of the line's unknown cells, in line order.
  const spots: { row: number; col: number }[] = [];
  if (pick.isRow) {
    for (let x = 0; x < W; x++) if (pick.cells[x] === UNKNOWN) spots.push({ row: pick.idx, col: x });
  } else {
    for (let y = 0; y < p.height; y++) if (pick.cells[y] === UNKNOWN) spots.push({ row: y, col: pick.idx });
  }
  for (const { row, col } of spots) {
    if (st.trials >= TRIAL_BUDGET) return { kind: 'none' };
    const cell = row * W + col;
    // Both sides must be tried: a filled trial that contradicts only forces
    // empty when the empty trial itself survives (line feasibility is
    // necessary, not sufficient, for a global solution, so both sides can
    // fail — and that means the grid has no solution at all).
    let filledOk = false;
    let emptyOk = false;
    st.trials++;
    {
      const trial = Int8Array.from(grid);
      trial[cell] = FILLED;
      filledOk = propagate(trial, p, row, col);
    }
    st.trials++;
    {
      const trial = Int8Array.from(grid);
      trial[cell] = EMPTY;
      emptyOk = propagate(trial, p, row, col);
    }
    if (!filledOk && !emptyOk) return { kind: 'contradiction' };
    if (!filledOk) {
      grid[cell] = EMPTY;
      return { kind: 'forced', row, col };
    }
    if (!emptyOk) {
      grid[cell] = FILLED;
      return { kind: 'forced', row, col };
    }
  }
  return { kind: 'none' };
}

// Bump the activity of every decision cell on the current path: a
// contradiction here means those decisions jointly rule this branch out,
// so they are the cells the search should focus on.
function bumpActivity(st: SearchState): void {
  for (const d of st.decisions) st.activity[d] = st.activity[d]! + st.actInc;
  st.actInc /= 0.95;
  if (st.actInc > 1e100) {
    for (let i = 0; i < st.activity.length; i++) st.activity[i] = st.activity[i]! * 1e-100;
    st.actInc *= 1e-100;
  }
}
// fraction is farthest from 0.5 (row and column evidence agreeing makes the
// majority value the most likely correct guess), with the majority value to
// try first. Combined fractions are far more reliable than one line's: a
// cell that looks 0.9 filled in its row but 0.1 in its column is a coin flip.
function pickBranchCell(grid: Int8Array, p: Puzzle, st: SearchState): { cell: number; value: number } | null {
  const { width: W, height: H } = p;
  const rowCells = new Int8Array(W);
  const colCells = new Int8Array(H);
  const rowFrac: Float64Array[] = new Array(H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowCells[x] = grid[y * W + x]!;
    rowFrac[y] = cachedFractions(st, true, y, p.rows[y]!, rowCells);
  }
  const colFrac: Float64Array[] = new Array(W);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colCells[y] = grid[y * W + x]!;
    colFrac[x] = cachedFractions(st, false, x, p.cols[x]!, colCells);
  }
  let bestCell = -1;
  let bestAct = -1;
  let bestConf = -1;
  let bestVal = FILLED;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] !== UNKNOWN) continue;
      const comb = (rowFrac[y]![x]! + colFrac[x]![y]!) / 2;
      const conf = Math.abs(comb - 0.5);
      const act = st.activity[y * W + x]!;
      // Highest activity first (learned hard core); confidence breaks ties
      // and rules while all activities are still zero.
      if (act > bestAct || (act === bestAct && conf > bestConf)) {
        bestAct = act;
        bestConf = conf;
        bestCell = y * W + x;
        bestVal = comb >= 0.5 ? FILLED : EMPTY;
      }
    }
  }
  if (bestCell < 0) return null;
  return { cell: bestCell, value: bestVal };
}
// Full probing: scan every unknown cell, try it both ways with propagation,
// and force the value whose opposite contradicts. Repeat whole scans until
// one forces nothing. A single cell's probe is weak on big random puzzles,
// but sweeping the whole grid repeatedly forces cascades that one line's
// probe never sees (on i005 this settles all but a handful of cells).
// Returns false only on a genuine contradiction. Stops early when the
// trial budget runs out (DFS then takes over) or when a scan forces nothing.
function fullProbe(grid: Int8Array, p: Puzzle, st: SearchState): boolean {
  for (;;) {
    if (!propagate(grid, p)) return false;
    if (isSolved(grid)) return true;
    let forced = 0;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (st.ftrials >= FULL_PROBE_BUDGET) return true;
      const r = Math.floor(cell / p.width);
      const c = cell % p.width;
      st.ftrials++;
      const t1 = Int8Array.from(grid);
      t1[cell] = FILLED;
      const okF = propagate(t1, p, r, c);
      st.ftrials++;
      const t2 = Int8Array.from(grid);
      t2[cell] = EMPTY;
      const okE = propagate(t2, p, r, c);
      if (!okF && !okE) return false;
      if (!okF) {
        grid[cell] = EMPTY;
        forced++;
      } else if (!okE) {
        grid[cell] = FILLED;
        forced++;
      }
    }
    if (forced === 0) return true;
    // Bail out of a probe that is barely moving: if a whole scan settled
    // fewer than 30 cells while most of the grid is still unknown, the
    // puzzle is probe-resistant and further scans just burn the wall.
    // (A nearly-solved grid is exempt: its late scans legitimately force
    // few cells.)
    if (forced < 30) {
      let known = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) known++;
      if (known * 2 < grid.length) return true;
    }
  }
}

// Deterministic: lines, cells and placements are tried in fixed order, and
// the budgets count work, not time. seedR/seedC name the one cell that
// changed since the caller's fixpoint, so propagation starts from just its
// row and column; (-1, -1) means a full sweep.
function search(grid: Int8Array, p: Puzzle, st: SearchState, seedR = -1, seedC = -1): boolean {
  if (st.nodes >= NODE_BUDGET) return false;
  if (st.nodes >= st.restartAt) {
    st.restartRequested = true;
    return false;
  }
  st.nodes++;
  st.depth++;
  if (!propagate(grid, p, seedR, seedC)) {
    bumpActivity(st);
    st.depth--;
    return false;
  }
  if (isSolved(grid)) {
    st.depth--;
    return true;
  }

  // Probe until it forces nothing more (shallow nodes only: deep probing
  // rarely pays for its trials).
  if (st.depth <= PROBE_DEPTH) {
    for (;;) {
      const r = probe(grid, p, st);
      if (r.kind === 'contradiction') {
        bumpActivity(st);
        st.depth--;
        return false;
      }
      if (r.kind === 'none') break;
      if (!propagate(grid, p, r.row, r.col)) {
        bumpActivity(st);
        st.depth--;
        return false;
      }
      if (isSolved(grid)) {
        st.depth--;
        return true;
      }
      if (st.nodes >= NODE_BUDGET) {
        st.depth--;
        return false;
      }
    }
  }

  const pick = pickLine(grid, p);
  if (pick === null) {
    st.depth--;
    return false;
  }
  const { width: W, height: H } = p;

  if (pick.count >= 2 && pick.count <= ENUM_LIMIT) {
    // Branch on every placement of the most constrained line.
    for (const placement of enumPlacements(pick.clue, pick.cells)) {
      const next = Int8Array.from(grid);
      if (pick.isRow) {
        for (let x = 0; x < W; x++) next[pick.idx * W + x] = placement[x]!;
      } else {
        for (let y = 0; y < H; y++) next[y * W + pick.idx] = placement[y]!;
      }
      if (search(next, p, st)) {
        grid.set(next);
        st.depth--;
        return true;
      }
      if (st.nodes >= NODE_BUDGET || st.restartRequested) {
        st.depth--;
        return false;
      }
    }
    st.depth--;
    return false;
  }

  // No line enumerates cheaply: branch on the unknown cell whose combined
  // row+column evidence is strongest (see pickBranchCell); try the majority
  // value first, then the other.
  const branch = pickBranchCell(grid, p, st);
  if (branch === null) {
    st.depth--;
    return false;
  }
  const cell = branch.cell;
  const cellR = Math.floor(cell / W);
  const cellC = cell % W;
  const order = branch.value === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
  st.decisions.push(cell);
  for (const value of order) {
    const next = Int8Array.from(grid);
    next[cell] = value;
    if (search(next, p, st, cellR, cellC)) {
      grid.set(next);
      st.decisions.pop();
      st.depth--;
      return true;
    }
    if (st.nodes >= NODE_BUDGET || st.restartRequested) {
      st.decisions.pop();
      st.depth--;
      return false;
    }
  }
  st.decisions.pop();
  st.depth--;
  return false;
}

function solvePuzzle(p: Puzzle): { grid: Int8Array; solved: boolean; nodes: number; trials: number; ftrials: number } {
  const cells = p.width * p.height;
  const st: SearchState = {
    nodes: 0,
    trials: 0,
    ftrials: 0,
    depth: 0,
    fracCache: new Map(),
    activity: new Float64Array(cells),
    actInc: 1,
    decisions: [],
    restartAt: 0,
    restartRequested: false,
  };
  // Restarts with a growing node allowance, VSIDS-style: each restart keeps
  // the learned activities (decayed) and re-searches from the root, so the
  // search escapes bad early subtrees instead of grinding through them.
  // All budgets still count total work, never the clock.
  // The base grid is propagation + full probing, computed once: every cell
  // it sets is proven forced, so every restart starts from it.
  const base = new Int8Array(cells);
  const baseOk = fullProbe(base, p, st);
  let restartLimit = Number(process.env.NONO_RESTART ?? 300);
  let grid = new Int8Array(cells);
  let solved = false;
  if (!baseOk) return { grid: base, solved: false, nodes: st.nodes, trials: st.trials, ftrials: st.ftrials };
  if (isSolved(base)) return { grid: base, solved: true, nodes: st.nodes, trials: st.trials, ftrials: st.ftrials };
  for (;;) {
    st.restartAt = st.nodes + restartLimit;
    st.restartRequested = false;
    grid = Int8Array.from(base);
    solved = search(grid, p, st);
    if (solved || !st.restartRequested) break;
    for (let i = 0; i < st.activity.length; i++) st.activity[i] = st.activity[i]! * 0.9;
    restartLimit = Math.floor(restartLimit * 1.5);
    if (st.nodes >= NODE_BUDGET) break;
  }
  return { grid, solved, nodes: st.nodes, trials: st.trials, ftrials: st.ftrials };
}

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    const { grid, solved, nodes, trials, ftrials } = solvePuzzle(puzzle);
    if (DEBUG) {
      process.stderr.write(`${id}: ${puzzle.width}x${puzzle.height} solved=${solved} nodes=${nodes} trials=${trials} ftrials=${ftrials}\n`);
    }
    const lines: string[] = [];
    for (let y = 0; y < puzzle.height; y++) {
      let row = '';
      for (let x = 0; x < puzzle.width; x++) {
        row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      }
      lines.push(row);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), lines.join('\n') + '\n');
    if (!solved) {
      // Still a well-formed answer (0 points for this instance), never a crash.
      process.stderr.write(`warning: ${id} unsolved within work budget\n`);
    }
  }
}

main();
