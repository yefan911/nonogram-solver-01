// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Original work written for this competition. Reads /input/<id>/puzzle.txt
// and writes /output/<id>/solution.txt ('#' filled, '.' empty).
//
// Method: exact line solving by forward/backward DP over the block clues,
// propagation to a fixed point over rows and columns (incremental: only
// lines dirtied by the last assignment are re-solved), probing at the root
// (each unknown cell tried both ways; a value that contradicts is ruled
// out and cells both trials agree on are forced), then depth-first search
// branching on whole placements of the most-constrained line. Fully
// deterministic: work is budgeted by node, trial and line-solve counts,
// never by the wall clock; no clock, environment or out-of-tree file is
// read as a source of variation. Puzzles the budgets cannot finish are
// answered with the best partial grid found (unknown cells empty), which
// is always a validly formatted answer.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets (node counts, not time).
const MAX_NODES_PER_PUZZLE = 5000;
const MAX_NODES_TOTAL = 20000;
const MAX_TRIALS_PER_PUZZLE = 30000;

let totalNodes = 0;
let totalLineSolves = 0;
const MAX_LINE_SOLVES_TOTAL = 300000;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// Scratch buffers reused across line solves (max line length is 70).
const SCR = {
  emptyBefore: new Int32Array(128),
  filledBefore: new Int32Array(128),
  fwd: new Uint8Array(64 * 129),
  bwd: new Uint8Array(64 * 130),
  canEmpty: new Uint8Array(128),
  fillMark: new Int32Array(129),
  cnt: new Float64Array(64 * 129),
};

// ---------------------------------------------------------------------------
// Line solving. `line` is an array-like of cell states (0/1/2), `clue` the
// block lengths. Returns false on contradiction, otherwise writes the forced
// cells into `out` (same states, UNKNOWN where undetermined) and returns true.
// Uses forward/backward feasibility DP over the blocks.
// ---------------------------------------------------------------------------
function solveLine(line, clue, out) {
  totalLineSolves++;
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = SCR;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

  const W1 = L + 1;
  const fwdN = (k + 1) * W1;
  fwd.fill(0, 0, fwdN);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return false;

  const W2 = L + 2;
  const bwdN = (k + 1) * W2;
  bwd.fill(0, 0, bwdN);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
        else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }

  canEmpty.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count the consistent placements of a line, capped at `cap`.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, cnt } = SCR;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  const n = (k + 1) * W1;
  cnt.fill(0, 0, n);
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v = cnt[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
      }
      cnt[base + i] = v > cap ? cap : v;
    }
  }
  return cnt[k * W1 + L];
}

// Enumerate every placement of `clue` on `line` consistent with known cells.
// Each placement is an Int8Array of length L (FILLED/EMPTY). Caps at `cap`.
function enumeratePlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const need = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) need[j] = need[j + 1] + clue[j] + 1;
  const rec = (j, pos) => {
    if (out.length >= cap) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    const last = L - (need[j + 1] === 0 ? len : len + need[j + 1]);
    for (let s = pos; s <= last; s++) {
      if (s > pos && line[s - 1] === FILLED) break;
      let bad = false;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { bad = true; break; }
      if (bad) continue;
      if (s > 0 && line[s - 1] === FILLED) continue;
      const e = s + len;
      if (e < L && line[e] === FILLED) continue;
      for (let i = s; i < e; i++) cur[i] = FILLED;
      rec(j + 1, e + 1);
      for (let i = s; i < e; i++) cur[i] = EMPTY;
      if (out.length >= cap) return;
      if (line[s] === FILLED) break;
    }
  };
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Propagation: line-solve the dirty rows/cols to a fixed point, in place.
// `rowDirty`/`colDirty` are consumed (cleared as solved). Returns
// 'solved' | 'stuck' | 'contradiction'.
// ---------------------------------------------------------------------------
function propagate(puzzle, grid, rowDirty, colDirty) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (;;) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const lineClue = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Probing: after line solving stalls, try each unknown cell both ways.
// A value that contradicts is ruled out (the other value, with all its
// propagated consequences, is kept); cells both trials agree on are forced.
// Repeats passes until a full pass moves nothing. Returns
// 'solved' | 'stuck' | 'contradiction'. Deterministic: fixed cell order,
// work counted in trials, never the clock.
// ---------------------------------------------------------------------------
function trial(puzzle, grid, cell, value) {
  const { width: W, height: H } = puzzle;
  const g = grid.slice();
  g[cell] = value;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  rowDirty[(cell / W) | 0] = 1;
  colDirty[cell % W] = 1;
  const status = propagate(puzzle, g, rowDirty, colDirty);
  return { grid: g, status };
}

function probe(puzzle, grid, budget) {
  const { width: W, height: H } = puzzle;
  let trials = 0;
  let status = propagate(puzzle, grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
  if (status !== 'stuck') return { status, trials };
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  for (let moved = true; moved; ) {
    moved = false;
    let setThisPass = 0;
    const countUnknown = () => {
      let n = 0;
      for (const v of grid) if (v === UNKNOWN) n++;
      return n;
    };
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (trials + 2 > budget) return { status: 'stuck', trials };
      const a = trial(puzzle, grid, cell, FILLED);
      trials++;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', trials };
      }
      const b = trial(puzzle, grid, cell, EMPTY);
      trials++;
      if (b.status === 'solved') {
        grid.set(b.grid);
        return { status: 'solved', trials };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return { status: 'contradiction', trials };
      }
      let changed = false;
      rowDirty.fill(0);
      colDirty.fill(0);
      if (a.status === 'contradiction') {
        // Cell must be EMPTY: keep b's grid with all its consequences.
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== b.grid[i]) {
            rowDirty[(i / W) | 0] = 1;
            colDirty[i % W] = 1;
          }
        }
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        // Cell must be FILLED: keep a's grid with all its consequences.
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== a.grid[i]) {
            rowDirty[(i / W) | 0] = 1;
            colDirty[i % W] = 1;
          }
        }
        grid.set(a.grid);
        changed = true;
      } else {
        // Cells both trials agree on are forced.
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            rowDirty[(i / W) | 0] = 1;
            colDirty[i % W] = 1;
            changed = true;
          }
        }
      }
      if (changed) {
        moved = true;
        const before = countUnknown();
        status = propagate(puzzle, grid, rowDirty, colDirty);
        if (status !== 'stuck') return { status, trials };
        setThisPass += before - countUnknown();
      }
      if (trials >= budget) return { status: 'stuck', trials };
      if (totalLineSolves >= MAX_LINE_SOLVES_TOTAL) return { status: 'stuck', trials };
    }
    // A pass that settles almost nothing on a mostly-unknown grid is not
    // going to converge: stop probing and let the search (or the next
    // puzzle) have the work budget.
    if (moved && setThisPass < 10 && countUnknown() > 100) return { status: 'stuck', trials };
  }
  return { status: 'stuck', trials };
}

// The unknown cell to branch on: the first unknown cell of the line with
// the fewest unknown cells.
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// The unsolved lines (rows and columns) with the fewest unknown cells,
// up to `limit` of them, best first.
function pickBranchCandidates(puzzle, grid, limit) {
  const { width: W, height: H } = puzzle;
  const cands = [];
  const consider = (isRow, index, n) => {
    if (n === 0) return;
    let at = cands.length;
    for (let i = 0; i < cands.length; i++) {
      if (n < cands[i].n) { at = i; break; }
    }
    if (at < limit) {
      cands.splice(at, 0, { isRow, index, n });
      if (cands.length > limit) cands.pop();
    }
  };
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    consider(true, y, n);
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    consider(false, x, n);
  }
  return cands;
}

// Depth-first search with cheap line propagation only (probing happens
// once, at the root, in solvePuzzle). Branches on whole placements of the
// most-constrained line. Returns a solved grid, or null when the node
// budget ran out / the tree was exhausted.
function search(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let nodes = 0;
  const lineBuf = new Int8Array(Math.max(W, H));
  const emptyRows = new Uint8Array(H);
  const emptyCols = new Uint8Array(W);
  const visit = (g, rowDirty, colDirty) => {
    if (nodes >= MAX_NODES_PER_PUZZLE || totalNodes >= MAX_NODES_TOTAL || totalLineSolves >= MAX_LINE_SOLVES_TOTAL) return null;
    nodes++;
    totalNodes++;
    const status = propagate(puzzle, g, rowDirty, colDirty);
    if (status === 'contradiction') return null;
    if (status === 'solved') return g;
    const cands = pickBranchCandidates(puzzle, g, 6);
    if (cands.length === 0) return null;
    // Among the most-constrained lines, take the one with fewest placements.
    let best = null;
    let bestCount = Infinity;
    for (const c of cands) {
      const L = c.isRow ? W : H;
      for (let i = 0; i < L; i++) {
        lineBuf[i] = c.isRow ? g[c.index * W + i] : g[i * W + c.index];
      }
      const clue = c.isRow ? puzzle.rows[c.index] : puzzle.cols[c.index];
      const cnt = countPlacements(lineBuf.subarray(0, L), clue, 257);
      if (cnt < bestCount) {
        bestCount = cnt;
        best = c;
        if (cnt <= 2) break;
      }
    }
    if (!best || bestCount < 2) return null;
    if (bestCount <= 256) {
      const L = best.isRow ? W : H;
      for (let i = 0; i < L; i++) {
        lineBuf[i] = best.isRow ? g[best.index * W + i] : g[i * W + best.index];
      }
      const clue = best.isRow ? puzzle.rows[best.index] : puzzle.cols[best.index];
      const placements = enumeratePlacements(lineBuf.subarray(0, L), clue, 257);
      for (const p of placements) {
        const next = g.slice();
        const ndRows = new Uint8Array(H);
        const ndCols = new Uint8Array(W);
        for (let i = 0; i < L; i++) {
          const v = p[i];
          if (best.isRow) {
            const idx = best.index * W + i;
            if (next[idx] !== v) {
              next[idx] = v;
              ndCols[i] = 1;
            }
          } else {
            const idx = i * W + best.index;
            if (next[idx] !== v) {
              next[idx] = v;
              ndRows[i] = 1;
            }
          }
        }
        const r = visit(next, ndRows, ndCols);
        if (r) return r;
        if (nodes >= MAX_NODES_PER_PUZZLE || totalNodes >= MAX_NODES_TOTAL) return null;
      }
      return null;
    }
    // Too many placements: branch on one unknown cell of the line.
    const L = best.isRow ? W : H;
    let cell = -1;
    for (let i = 0; i < L; i++) {
      const v = best.isRow ? g[best.index * W + i] : g[i * W + best.index];
      if (v === UNKNOWN) {
        cell = best.isRow ? best.index * W + i : i * W + best.index;
        break;
      }
    }
    for (const v of [FILLED, EMPTY]) {
      const next = g.slice();
      next[cell] = v;
      const ndRows = new Uint8Array(H);
      const ndCols = new Uint8Array(W);
      ndRows[(cell / W) | 0] = 1;
      ndCols[cell % W] = 1;
      const r = visit(next, ndRows, ndCols);
      if (r) return r;
      if (nodes >= MAX_NODES_PER_PUZZLE || totalNodes >= MAX_NODES_TOTAL) return null;
    }
    return null;
  };
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  return visit(grid, rowDirty, colDirty);
}

function solvePuzzle(puzzle) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  // Root probing first: it collapses the puzzles where single-cell trials
  // propagate (the smaller, denser ones). It is skipped quickly when it
  // cannot move anything, and its cost is bounded by a trial budget.
  const pr = probe(puzzle, grid, MAX_TRIALS_PER_PUZZLE);
  if (pr.status === 'solved') return grid;
  if (pr.status === 'contradiction') return grid;
  const solved = search(puzzle, grid);
  return solved ?? grid;
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
