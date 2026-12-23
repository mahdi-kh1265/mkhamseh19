/**
 * Build-time word vectors for the muse: PPMI + truncated SVD.
 *
 * "You shall know a word by the company it keeps" (Firth, 1957). Count which
 * content words appear within four words of each other, weight the counts by
 * positive pointwise mutual information (with the 0.75 context smoothing of
 * Levy, Goldberg & Dagan, 2015), then compress each word's row to a few dozen
 * numbers with a randomized SVD (Halko, Martinsson & Tropp, 2011). Levy &
 * Goldberg (2014) showed this is close kin to word2vec. No neural network,
 * a few seconds of arithmetic, ~200 KB shipped.
 */
import { mulberry32, type Cooc, type VectorsJSON } from './muse-core.ts';

type Sparse = { idx: Int32Array; val: Float64Array }[];

function gaussian(rand: () => number) {
  const u = Math.max(rand(), 1e-12), v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** Modified Gram–Schmidt on the columns of a (rows × k) column-major matrix. */
function orthonormalize(cols: Float64Array[]) {
  for (let j = 0; j < cols.length; j++) {
    const c = cols[j];
    for (let i = 0; i < j; i++) {
      let d = 0;
      for (let r = 0; r < c.length; r++) d += c[r] * cols[i][r];
      for (let r = 0; r < c.length; r++) c[r] -= d * cols[i][r];
    }
    let n = 0;
    for (let r = 0; r < c.length; r++) n += c[r] * c[r];
    n = Math.sqrt(n) || 1;
    for (let r = 0; r < c.length; r++) c[r] /= n;
  }
}

/** Jacobi eigen-decomposition of a small symmetric matrix. */
function jacobi(A: number[][]) {
  const n = A.length;
  const V = A.map((_, i) => A.map((__, j) => (i === j ? 1 : 0)));
  const a = A.map((r) => [...r]);
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] ** 2;
    if (off < 1e-18) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-15) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  return { values: a.map((r, i) => r[i]), vectors: V };
}

export function buildVectors(cooc: Cooc, opts: { maxWords?: number; dim?: number; minCount?: number } = {}): VectorsJSON {
  const { maxWords = 6000, dim = 48, minCount = 3 } = opts;

  // vocabulary: content words by total co-occurrence mass
  const mass = new Map<string, number>();
  for (const [w, row] of Object.entries(cooc)) {
    let t = 0;
    for (const n of Object.values(row)) t += n;
    mass.set(w, t);
  }
  const words = [...mass.entries()].filter(([, n]) => n >= minCount).sort((a, b) => b[1] - a[1]).slice(0, maxWords).map(([w]) => w);
  const index = new Map(words.map((w, i) => [w, i]));
  const V = words.length;

  // PPMI with smoothed context distribution
  const ctxMass = new Float64Array(V);
  let total = 0;
  for (const w of words) for (const [c, n] of Object.entries(cooc[w])) {
    const j = index.get(c);
    if (j === undefined) continue;
    ctxMass[j] += n;
    total += n;
  }
  let ctxSmooth = 0;
  const ctxPow = new Float64Array(V);
  for (let j = 0; j < V; j++) { ctxPow[j] = ctxMass[j] ** 0.75; ctxSmooth += ctxPow[j]; }

  const rows: Sparse = words.map((w) => {
    const entries: [number, number][] = [];
    let rowTotal = 0;
    for (const [c, n] of Object.entries(cooc[w])) if (index.has(c)) rowTotal += n;
    for (const [c, n] of Object.entries(cooc[w])) {
      const j = index.get(c);
      if (j === undefined) continue;
      const pmi = Math.log((n / total) / ((rowTotal / total) * (ctxPow[j] / ctxSmooth)));
      if (pmi > 0) entries.push([j, pmi]);
    }
    return { idx: Int32Array.from(entries.map((e) => e[0])), val: Float64Array.from(entries.map((e) => e[1])) };
  });

  // randomized SVD: A (V×V sparse) ≈ Q B, then eigen-decompose B Bᵀ
  const rand = mulberry32(1265);
  const l = dim + 10;
  const mulA = (X: Float64Array[]) => X.map((x) => {
    const y = new Float64Array(V);
    rows.forEach((r, i) => { let s = 0; for (let k = 0; k < r.idx.length; k++) s += r.val[k] * x[r.idx[k]]; y[i] = s; });
    return y;
  });
  const mulAt = (Y: Float64Array[]) => Y.map((y) => {
    const x = new Float64Array(V);
    rows.forEach((r, i) => { const yi = y[i]; if (yi) for (let k = 0; k < r.idx.length; k++) x[r.idx[k]] += r.val[k] * yi; });
    return x;
  });

  let Q = mulA(Array.from({ length: l }, () => Float64Array.from({ length: V }, () => gaussian(rand))));
  orthonormalize(Q);
  for (let it = 0; it < 2; it++) {
    const Z = mulAt(Q);
    orthonormalize(Z);
    Q = mulA(Z);
    orthonormalize(Q);
  }
  const B = mulAt(Q); // rows of B as l vectors of length V (B = Qᵀ A)
  const BBt = B.map((bi) => B.map((bj) => { let s = 0; for (let k = 0; k < V; k++) s += bi[k] * bj[k]; return s; }));
  const { values, vectors } = jacobi(BBt);
  const order = values.map((v, i) => [v, i] as const).sort((a, b) => b[0] - a[0]).slice(0, dim);

  // word vectors = Q · U_b · Σ^0.5   (Σ = sqrt of eigenvalues; exponent 0.5 per Levy et al.)
  const out = new Int8Array(V * dim);
  for (let r = 0; r < V; r++) {
    const vec = new Float64Array(dim);
    order.forEach(([val, k], d) => {
      let s = 0;
      for (let i = 0; i < l; i++) s += Q[i][r] * vectors[i][k];
      vec[d] = s * Math.pow(Math.sqrt(Math.max(val, 0)), 0.5);
    });
    let n = 0;
    for (const x of vec) n += x * x;
    n = Math.sqrt(n) || 1;
    for (let d = 0; d < dim; d++) out[r * dim + d] = Math.round((vec[d] / n) * 127);
  }
  return { dim, words, data: Buffer.from(out.buffer).toString('base64') };
}
