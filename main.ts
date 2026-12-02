// Nonogram solver v3: exact DP line propagation + probing + BP-marginal decimation.
// Deterministic: every budget counts work (line solves / nodes / trials), never the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const U = 0, F = 1, E = 2;
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const CAP = 1e12;

function solvePuzzle(W, H, rows, cols, workBudget, nodeBudget) {
  const N = W * H, ML = Math.max(W, H);
  let MK = 0;
  for (const c of rows) MK = Math.max(MK, c.length);
  for (const c of cols) MK = Math.max(MK, c.length);
  const fwd = new Uint8Array((MK + 1) * (ML + 1));
  const bwd = new Uint8Array((MK + 1) * (ML + 2));
  const fc = new Float64Array((MK + 1) * (ML + 1));
  const bc = new Float64Array((MK + 1) * (ML + 2));
  const eb = new Int32Array(ML + 1), fb = new Int32Array(ML + 1);
  const lb = new Int8Array(ML), ob = new Int8Array(ML);
  const pb = new Float64Array(ML), dm = new Float64Array(ML + 1);
  const wP = new Float64Array(ML + 1), wE = new Float64Array(ML + 1);
  const ww = new Float64Array(ML), we = new Float64Array(ML);
  const bpR = new Float64Array(N).fill(0.5), bpC = new Float64Array(N).fill(0.5);
  const bpL = new Float64Array(N);

  const eout = new Int8Array(ML);
  const rowPb = new Float64Array(N), colPb = new Float64Array(N);
  const rowCnt = new Float64Array(H).fill(Infinity), colCnt = new Float64Array(W).fill(Infinity);
  const rowUnk = new Int32Array(H), colUnk = new Int32Array(W);
  const mdR = new Uint8Array(H).fill(1), mdC = new Uint8Array(W).fill(1);
  let work = 0, nodes = 0, lastTot = 0;

  // Analyse one line (lb[0..L), clue): forced cells to ob, fill probs to pb (when cnt),
  // total placements to lastTot. Returns 1 when some placement fits, 0 on contradiction.
  function analyze(L, clue, cnt) {
    const k = clue.length, W1 = L + 1, W2 = L + 2;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (lb[i] === E ? 1 : 0);
      fb[i + 1] = fb[i] + (lb[i] === F ? 1 : 0);
    }
    const nE = (a, b) => eb[b] - eb[a] === 0;
    const nF = (a, b) => fb[b] - fb[a] === 0;
    for (let i = 0; i <= L; i++) fwd[i] = nF(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], o = j * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[o + i - 1] === 1 && lb[i - 1] !== F;
        const s = i - len;
        if (!ok && s >= 0 && nE(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && lb[s - 1] !== F && fwd[(j - 1) * W1 + s - 1] === 1;
        }
        fwd[o + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return 0;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = nF(i, L) ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j], o = j * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = lb[i] !== F && bwd[o + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && nE(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && lb[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
        }
        bwd[o + i] = ok ? 1 : 0;
      }
    }
    if (!cnt) {
      for (let c = 0; c < L; c++) {
        if (lb[c] !== U) { ob[c] = lb[c]; continue; }
        let canF = false, canE = false;
        for (let j = 0; j <= k && !(canF && canE); j++) {
          if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) canE = true;
        }
        for (let j = 0; j < k && !canF; j++) {
          const len = clue[j];
          for (let s = c - len + 1; s <= c && !canF; s++) {
            if (s < 0 || s + len > L || !nE(s, s + len)) continue;
            const lv = j === 0 ? fwd[s] === 1 : s >= 1 && lb[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
            if (!lv) continue;
            const e = s + len;
            const rv = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && lb[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
            if (rv) canF = true;
          }
        }
        if (!canF && !canE) return 0;
        ob[c] = canF && canE ? U : (canF ? F : E);
      }
      return 1;
    }
    for (let i = 0; i <= L; i++) fc[i] = nF(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) fc[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], o = j * W1;
      for (let i = 1; i <= L; i++) {
        let v = lb[i - 1] !== F ? fc[o + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && nE(s, i)) {
          v += j === 1 ? fc[s] : (s >= 1 && lb[s - 1] !== F ? fc[(j - 1) * W1 + s - 1] : 0);
        }
        fc[o + i] = v > CAP ? CAP : v;
      }
    }
    for (let i = 0; i <= L; i++) bc[k * W2 + i] = nF(i, L) ? 1 : 0;
    for (let j = 0; j < k; j++) bc[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j], o = j * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = lb[i] !== F ? bc[o + i + 1] : 0;
        const e = i + len;
        if (e <= L && nE(i, e)) {
          v += j === k - 1 ? bc[k * W2 + e] : (e < L && lb[e] !== F ? bc[(j + 1) * W2 + e + 1] : 0);
        }
        bc[o + i] = v > CAP ? CAP : v;
      }
    }
    lastTot = fc[k * W1 + L];
    for (let c = 0; c <= L; c++) dm[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!nE(s, s + len)) continue;
        const lv = j === 0 ? fc[s] : (s >= 1 && lb[s - 1] !== F ? fc[j * W1 + s - 1] : 0);
        if (!lv) continue;
        const e = s + len;
        const rv = j === k - 1 ? bc[k * W2 + e] : (e < L && lb[e] !== F ? bc[(j + 1) * W2 + e + 1] : 0);
        if (!rv) continue;
        const w = lv * rv > CAP ? CAP : lv * rv;
        dm[s] += w; dm[e] -= w;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += dm[c];
      let ew = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          ew += fc[j * W1 + c] * bc[j * W2 + c + 1];
          if (ew > CAP) ew = CAP;
        }
      }
      const tot = run + ew;
      if (tot <= 0) return 0;
      pb[c] = run / tot;
      ob[c] = lb[c] !== U ? lb[c] : (run > 0 && ew > 0 ? U : (run > 0 ? F : E));
    }
    return 1;
  }

  // Weighted line marginals: lb[0..L), clue, per-cell weights ww[0..L) (belief filled
  // from the perpendicular factor) -> pb[0..L). Returns 1 when some placement fits.
  function bpm(L, clue) {
    const k = clue.length, W1 = L + 1, W2 = L + 2;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (lb[i] === E ? 1 : 0);
      fb[i + 1] = fb[i] + (lb[i] === F ? 1 : 0);
    }
    for (let j = 0; j <= k; j++) { fc[j * W1] = 0; bc[j * W2 + L] = 0; }
    const nE = (a, b) => eb[b] - eb[a] === 0;
    const nF = (a, b) => fb[b] - fb[a] === 0;
    for (let c = 0; c < L; c++) { const x = Math.min(0.98, Math.max(0.02, ww[c])); ww[c] = x; we[c] = 1 - x; }
    wP[0] = 1; for (let i = 0; i < L; i++) wP[i + 1] = wP[i] * ww[i];
    wE[0] = 1; for (let i = 0; i < L; i++) wE[i + 1] = wE[i] * we[i];
    for (let i = 0; i <= L; i++) fc[i] = nF(0, i) ? wE[i] : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], o = j * W1;
      for (let i = 1; i <= L; i++) {
        let v = lb[i - 1] !== F ? fc[o + i - 1] * we[i - 1] : 0;
        const q = i - len;
        if (q >= 0 && nE(q, i)) {
          const bw = wP[i] / wP[q];
          const lv = j === 1 ? fc[q] : (q >= 1 && lb[q - 1] !== F ? fc[(j - 1) * W1 + q - 1] * we[q - 1] : 0);
          v += lv * bw;
        }
        fc[o + i] = v;
      }
    }
    for (let i = 0; i <= L; i++) bc[k * W2 + i] = nF(i, L) ? (wE[L] / wE[i]) : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j], o = j * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = lb[i] !== F ? bc[o + i + 1] * we[i] : 0;
        const e = i + len;
        if (e <= L && nE(i, e)) {
          const bw = wP[e] / wP[i];
          if (j === k - 1) v += bw * bc[k * W2 + e];
          else if (e < L && lb[e] !== F) v += bw * we[e] * bc[(j + 1) * W2 + e + 1];
        }
        bc[o + i] = v;
      }
    }
    const tot = fc[k * W1 + L];
    if (tot <= 0) return 0;
    for (let i = 0; i <= L; i++) dm[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let q = 0; q + len <= L; q++) {
        if (!nE(q, q + len)) continue;
        const bw = wP[q + len] / wP[q];
        const lv = j === 0 ? fc[q] : (q >= 1 && lb[q - 1] !== F ? fc[j * W1 + q - 1] * we[q - 1] : 0);
        if (!lv) continue;
        const e = q + len;
        const rv = j === k - 1 ? bc[k * W2 + e] : (e < L && lb[e] !== F ? bc[(j + 1) * W2 + e + 1] * we[e] : 0);
        if (!rv) continue;
        const wg = lv * bw * rv;
        dm[q] += wg; dm[e] -= wg;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += dm[c];
      let ew = 0;
      for (let j = 0; j <= k; j++) {
        const a = fc[j * W1 + c], b = bc[j * W2 + c + 1];
        if (a > 0 && b > 0) ew += a * we[c] * b;
      }
      const t = run + ew;
      pb[c] = lb[c] === F ? 1 : (lb[c] === E ? 0 : (t > 0 ? run / t : 0.5));
    }
    return 1;
  }

  // Loopy BP: iterate row/col factors with cavity correction (divide out each cell's
  // own perpendicular message via odds). Messages for known cells are forced to 0/1.
  function runBP(g, it) {
    for (let t = 0; t < it; t++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { lb[x] = g[y * W + x]; ww[x] = bpC[y * W + x]; }
        if (!bpm(W, rows[y])) return 0;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (g[i] !== U) { bpR[i] = g[i] === F ? 1 : 0; continue; }
          const mc = Math.min(0.999999, Math.max(0.000001, pb[x]));
          const wc = Math.min(0.98, Math.max(0.02, ww[x]));
          const oq = (mc / (1 - mc)) * ((1 - wc) / wc);
          bpR[i] = 0.5 * bpR[i] + 0.5 * (oq / (1 + oq));
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { lb[y] = g[y * W + x]; ww[y] = bpR[y * W + x]; }
        if (!bpm(H, cols[x])) return 0;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (g[i] !== U) { bpC[i] = g[i] === F ? 1 : 0; continue; }
          const mc = Math.min(0.999999, Math.max(0.000001, pb[y]));
          const wc = Math.min(0.98, Math.max(0.02, ww[y]));
          const oq = (mc / (1 - mc)) * ((1 - wc) / wc);
          bpC[i] = 0.5 * bpC[i] + 0.5 * (oq / (1 + oq));
        }
      }
    }
    return 1;
  }

  // Enumerate every placement of the line in lb consistent with clue (at most cap),
  // calling cb with a full F/E line per placement. Returns the count found.
  function enumLine(L, clue, cap, cb) {
    const k = clue.length;
    const ln = lb.slice();
    let count = 0, stop = false;
    const rec = (j, pos) => {
      if (stop) return;
      if (j === k) {
        for (let i = (k > 0 ? pos - 1 : pos); i < L; i++) if (ln[i] === F) return;
        for (let i = (k > 0 ? pos - 1 : pos); i < L; i++) eout[i] = E;
        count++;
        cb(eout.slice());
        if (count >= cap) stop = true;
        return;
      }
      const len = clue[j];
      let minRem = 0;
      for (let t = j; t < k; t++) minRem += clue[t] + (t > j ? 1 : 0);
      for (let s = pos; s + minRem <= L; s++) {
        let ok = true;
        for (let i = pos; i < s; i++) if (ln[i] === F) { ok = false; break; }
        if (!ok) continue;
        for (let i = s; i < s + len; i++) if (ln[i] === E) { ok = false; break; }
        if (!ok) continue;
        if (j < k - 1 && (s + len >= L || ln[s + len] === F)) continue;
        for (let i = pos; i < s; i++) eout[i] = E;
        for (let i = s; i < s + len; i++) eout[i] = F;
        if (j > 0) eout[pos - 1] = E;
        rec(j + 1, s + len + 1);
        if (stop) return;
      }
    };
    rec(0, 0);
    return count;
  }

  // Propagate to a fixed point. 0 solved, 1 stuck, 2 contradiction, 3 work budget out.
  function propagate(g, dr, dc, track) {
    let more = true;
    while (more) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!dr[y]) continue;
        dr[y] = 0;
        for (let x = 0; x < W; x++) lb[x] = g[y * W + x];
        if (++work > workBudget) return 3;
        if (!analyze(W, rows[y], false)) return 2;
        for (let x = 0; x < W; x++) {
          if (ob[x] !== lb[x]) { g[y * W + x] = ob[x]; dc[x] = 1; more = true; if (track) { mdR[y] = 1; mdC[x] = 1; } }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!dc[x]) continue;
        dc[x] = 0;
        for (let y = 0; y < H; y++) lb[y] = g[y * W + x];
        if (++work > workBudget) return 3;
        if (!analyze(H, cols[x], false)) return 2;
        for (let y = 0; y < H; y++) {
          if (ob[y] !== lb[y]) { g[y * W + x] = ob[y]; dr[y] = 1; more = true; if (track) { mdR[y] = 1; mdC[x] = 1; } }
        }
      }
    }
    for (let i = 0; i < N; i++) if (g[i] === U) return 1;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) lb[x] = g[y * W + x];
      if (!analyze(W, rows[y], false)) return 2;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) lb[y] = g[y * W + x];
      if (!analyze(H, cols[x], false)) return 2;
    }
    return 0;
  }

  function trial(g, cell, v) {
    const t = g.slice();
    t[cell] = v;
    const dr = new Uint8Array(H), dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1; dc[cell % W] = 1;
    return { st: propagate(t, dr, dc, false), t };
  }

  // Probing: try unknown cells both ways, most constrained first, capped trials.
  function probe(g, cap) {
    const ru = new Int32Array(H), cu = new Int32Array(W);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (g[y * W + x] === U) { ru[y]++; cu[x]++; }
    const cand = [];
    for (let cell = 0; cell < N; cell++) {
      if (g[cell] !== U) continue;
      cand.push([Math.min(ru[(cell / W) | 0], cu[cell % W]), cell]);
    }
    cand.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    let trials = 0;
    for (let pass = 0; pass < 2; pass++) {
      let moved = false;
      for (const [, cell] of cand) {
        if (g[cell] !== U) continue;
        if (trials >= cap || work > workBudget) return 1;
        trials++;
        const a = trial(g, cell, F);
        if (a.st === 0) { g.set(a.t); return 0; }
        const b = trial(g, cell, E);
        if (b.st === 0) { g.set(b.t); return 0; }
        if (a.st === 2 && b.st === 2) return 2;
        if (a.st === 2) { g.set(b.t); moved = true; continue; }
        if (b.st === 2) { g.set(a.t); moved = true; continue; }
        let ch = false;
        for (let i = 0; i < N; i++) {
          if (g[i] === U && a.t[i] !== U && a.t[i] === b.t[i]) { g[i] = a.t[i]; ch = true; }
        }
        if (ch) {
          const dr = new Uint8Array(H).fill(1), dc = new Uint8Array(W).fill(1);
          const r = propagate(g, dr, dc, false);
          if (r === 0) return 0;
          if (r === 2) return 2;
          moved = true;
        }
      }
      if (!moved) return 1;
    }
    return 1;
  }

  // Iterative DPLL: explicit decision stack (grid snapshots), decimation by
  // combined row/column marginals, placement branching on near-determined lines.
  function solve() {
    let g = new Int8Array(N);
    const stack = []; // frames {g, alts, i} ; alts = list of {cell, v} or {line}
    let level = 0, bpDirty = true, fixedSinceBP = 0;
    const allDirty = () => [new Uint8Array(H).fill(1), new Uint8Array(W).fill(1)];
    while (true) {
      const [dr, dc] = allDirty();
      let st = propagate(g, dr, dc, true);
      if (st === 0) return g;
      if (st === 2 || st === 3) {
        // backtrack to the next untried alternative
        let ok = false;
        while (stack.length > 0) {
          const fr = stack[stack.length - 1];
          if (fr.i < fr.alts.length) {
            g = fr.g.slice();
            mdR.fill(1); mdC.fill(1);
            const a = fr.alts[fr.i++];
            applyAlt(g, a);
            bpDirty = true;
            ok = true;
            break;
          }
          stack.pop();
          level--;
        }
        if (!ok) return null;
        continue;
      }
      if (N <= 3000 && level % 100 === 0) {
        const pr = probe(g, level === 0 ? 3000 : 400);
        mdR.fill(1); mdC.fill(1);
        if (pr === 0) return g;
        if (pr === 2) continue; // contradiction handled by propagate next loop
        const [dr2, dc2] = allDirty();
        st = propagate(g, dr2, dc2, true);
        if (st === 0) return g;
        if (st === 2 || st === 3) continue;
      }
      if (bpDirty || fixedSinceBP >= 200) {
        if (!runBP(g, bpDirty && level > 0 ? 6 : (level === 0 ? 25 : 8))) return null;
        bpDirty = false; fixedSinceBP = 0;
        for (let i = 0; i < N; i++) {
          if (g[i] !== U) { bpL[i] = 0; continue; }
          const a = Math.min(0.999999, Math.max(0.000001, bpR[i])), b = Math.min(0.999999, Math.max(0.000001, bpC[i]));
          bpL[i] = Math.log(a / (1 - a)) + Math.log(b / (1 - b));
        }
      }
      if (++nodes > nodeBudget || work > workBudget) return null;
      // Batch decimation first (skips the marginal scan when certain cells exist).
      {
        const cand = [];
        for (let i = 0; i < N; i++) if (g[i] === U && Math.abs(bpL[i]) >= 9.0) cand.push(i);
        if (cand.length > 0) {
          cand.sort((x, y) => Math.abs(bpL[y]) - Math.abs(bpL[x]));
          const K = Math.min(100, cand.length);
          const batch = [];
          for (let t = 0; t < K; t++) batch.push({ cell: cand[t], v: bpL[cand[t]] >= 0 ? F : E });
          const flip = batch.slice();
          flip[flip.length - 1] = { cell: flip[flip.length - 1].cell, v: flip[flip.length - 1].v === F ? E : F };
          stack.push({ g: g.slice(), alts: [{ batch }, { batch: flip }], i: 1 });
          applyAlt(g, stack[stack.length - 1].alts[0]);
          fixedSinceBP += K; level++;
          continue;
        }
      }
      // Marginals, recomputed only for lines whose cells changed.
      let bad = false;
      for (let y = 0; y < H; y++) {
        if (!mdR[y]) continue;
        mdR[y] = 0;
        for (let x = 0; x < W; x++) lb[x] = g[y * W + x];
        if (!analyze(W, rows[y], true)) { bad = true; break; }
        rowCnt[y] = lastTot;
        let u = 0; for (let x = 0; x < W; x++) { rowPb[y * W + x] = pb[x]; if (g[y * W + x] === U) u++; }
        rowUnk[y] = u;
      }
      if (bad) continue;
      for (let x = 0; x < W; x++) {
        if (!mdC[x]) continue;
        mdC[x] = 0;
        for (let y = 0; y < H; y++) lb[y] = g[y * W + x];
        if (!analyze(H, cols[x], true)) { bad = true; break; }
        colCnt[x] = lastTot;
        let u = 0; for (let y = 0; y < H; y++) { colPb[y * W + x] = pb[y]; if (g[y * W + x] === U) u++; }
        colUnk[x] = u;
      }
      if (bad) continue;
      let bl = null, bcnt = Infinity;
      for (let y = 0; y < H; y++) if (rowUnk[y] > 0 && rowCnt[y] < bcnt) { bcnt = rowCnt[y]; bl = { axis: 0, idx: y }; }
      for (let x = 0; x < W; x++) if (colUnk[x] > 0 && colCnt[x] < bcnt) { bcnt = colCnt[x]; bl = { axis: 1, idx: x }; }
      if (!bl) return null;
      if (bl.axis === 0) {
        for (let x = 0; x < W; x++) lb[x] = g[bl.idx * W + x];
        bl = { axis: 0, idx: bl.idx, lb: lb.slice(), clue: rows[bl.idx] };
      } else {
        for (let y = 0; y < H; y++) lb[y] = g[y * W + bl.idx];
        bl = { axis: 1, idx: bl.idx, lb: lb.slice(), clue: cols[bl.idx] };
      }
      const L = bl.axis === 0 ? W : H;
      for (let i = 0; i < L; i++) lb[i] = bl.lb[i];
      let alts;
      if (bcnt <= 96) {
        alts = [];
        enumLine(L, bl.clue, 97, (pl) => {
          alts.push({ axis: bl.axis, idx: bl.idx, pl: pl.slice(0, L) });
        });
        if (alts.length === 0) return null;
        for (const a of alts) {
          let sc = 0;
          for (let t = 0; t < L; t++) {
            const cell = a.axis === 0 ? a.idx * W + t : t * W + a.idx;
            sc += a.pl[t] === F ? bpL[cell] : -bpL[cell];
          }
          a.sc = sc;
        }
        alts.sort((x, y) => y.sc - x.sc);
        fixedSinceBP += L;
      } else {
        let cell = -1, bd = -1;
        for (let i = 0; i < N; i++) if (g[i] === U && Math.abs(bpL[i]) > bd) { bd = Math.abs(bpL[i]); cell = i; }
        if (cell < 0) return null;
        alts = bpL[cell] >= 0 ? [{ cell, v: F }, { cell, v: E }] : [{ cell, v: E }, { cell, v: F }];
        fixedSinceBP += 1;
      }
      stack.push({ g: g.slice(), alts, i: 1 });
      applyAlt(g, alts[0]);
      level++;
    }
  }

  function applyAlt(g, a) {
    if (a.batch !== undefined) {
      for (const c of a.batch) {
        g[c.cell] = c.v;
        mdR[(c.cell / W) | 0] = 1; mdC[c.cell % W] = 1;
      }
      return;
    }
    if (a.cell !== undefined) {
      g[a.cell] = a.v;
      mdR[(a.cell / W) | 0] = 1; mdC[a.cell % W] = 1;
      return;
    }
    if (a.axis === 0) {
      for (let x = 0; x < W; x++) g[a.idx * W + x] = a.pl[x];
      mdR[a.idx] = 1; mdC.fill(1);
    } else {
      for (let y = 0; y < H; y++) g[y * W + a.idx] = a.pl[y];
      mdC[a.idx] = 1; mdR.fill(1);
    }
  }

  const solved = solve();
  const g0 = new Int8Array(N);
  return { grid: solved ?? g0, solved: !!solved, work, nodes };
}

for (const id of readdirSync(IN).sort()) {
  const lines = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  const N = W * H;
  const wb = N > 3000 ? 900000 : N > 1500 ? 400000 : 150000;
  const nb = N > 3000 ? 6000 : N > 1500 ? 4000 : 2000;
  const { grid, solved, work, nodes } = solvePuzzle(W, H, rows, cols, wb, nb);
  let out = '';
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === F ? '#' : '.';
    out += s + '\n';
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), out);
}
