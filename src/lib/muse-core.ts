/**
 * Stochastic Muse — shared core (used at build time and in the browser).
 *
 * Model: hierarchical Dirichlet n-grams (MacKay & Peto, 1995), over words and
 * over part-of-speech tags. Posterior predictive:
 *   P(w|u,v) = (c(u,v,w) + a2 * P(w|v)) / (c(u,v) + a2)
 *   P(w|v)   = (c(v,w)   + a1 * P(w))   / (c(v)   + a1)
 *   P(w)     = (c(w)     + b)          / (N      + b*V)
 *
 * Legibility: a tiny logistic model over acceptability features, chiefly
 * SLOR (Lau, Clark & Lappin 2017) — log-probability minus unigram
 * log-probability, per token. Subtracting the unigram term means a rare or
 * strange word is not punished for being rare; only for not fitting where
 * it sits. That is what lets odd metaphors through while word salad fails.
 * Calibrated at build time on real lines vs. scrambled ones.
 */

export const BOS = '<s>';
export const EOS = '</s>';
export const BREAKS = new Set([',', ':', ';', '—']);

export const STOP = new Set(
  ('a an the and or but of to in on at by for from with as is am are was were be been ' +
    'i my me you your he she it its we our they their them this that these those ' +
    'not no so if than then into out up do does did have has had will would can could ' +
    'must should what who which when why how all each even just only too very own ' +
    'myself himself itself one there here').split(' '),
);

export function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const isWord = (t: string) => /[a-zA-ZÀ-ÿ]/.test(t);

// ---------------------------------------------------------------------------
// Tokenizing
// ---------------------------------------------------------------------------
function clean(text: string): string {
  return text
    .replace(/<[^>]+>/g, ' ')
    .replace(/[“”"«»]/g, ' ')
    .replace(/[’‘]/g, "'")
    .replace(/[()\[\]]/g, ' ')
    .replace(/\s[–-]\s/g, ' — ')
    .replace(/\?/g, ' ? ')
    .replace(/!/g, ' ! ');
}

/** Text → sentences → tokens (words, and , : ; — as their own tokens). */
export function tokenize(text: string): string[][] {
  const sentences: string[][] = [];
  let cur: string[] = [];
  const re = /[a-zA-ZÀ-ÿ]+(?:['-][a-zA-ZÀ-ÿ]+)*|[.!?]|[,:;]|—/g;
  for (const m of clean(text).matchAll(re)) {
    const t = m[0];
    if (t === '.' || t === '!' || t === '?') {
      if (cur.length) sentences.push(t === '?' ? [...cur, '?'] : cur);
      cur = [];
    } else {
      cur.push(t === 'I' || t.startsWith("I'") ? t : t.toLowerCase());
    }
  }
  if (cur.length) sentences.push(cur);
  return sentences;
}

// ---------------------------------------------------------------------------
// Coarse POS tags
// ---------------------------------------------------------------------------
export type Tag = 'N' | 'PRO' | 'V' | 'ADJ' | 'ADV' | 'P' | 'C' | 'D' | 'NUM' | 'X' | ',' | '?';
export const tagOfPunct = (t: string): Tag | null => (BREAKS.has(t) ? ',' : t === '?' ? '?' : null);

// ---------------------------------------------------------------------------
// Counts (serializable)
// ---------------------------------------------------------------------------
export type Rec = Record<string, number>;
export type Rec2 = Record<string, Rec>;

export type NgramCounts = { uni: Rec; bi: Rec2; tri: Rec2 };

export function emptyCounts(): NgramCounts {
  return { uni: {}, bi: {}, tri: {} };
}

export function addSeq(c: NgramCounts, seq: string[], weight = 1) {
  const s = [BOS, BOS, ...seq, EOS];
  for (let i = 2; i < s.length; i++) {
    const u = s[i - 2], v = s[i - 1], w = s[i];
    c.uni[w] = (c.uni[w] ?? 0) + weight;
    (c.bi[v] ??= {})[w] = (c.bi[v][w] ?? 0) + weight;
    const k = u + ' ' + v;
    (c.tri[k] ??= {})[w] = (c.tri[k][w] ?? 0) + weight;
  }
}

export function mergeCounts(into: NgramCounts, from: NgramCounts, scale = 1) {
  for (const [w, n] of Object.entries(from.uni)) into.uni[w] = (into.uni[w] ?? 0) + n * scale;
  for (const key of ['bi', 'tri'] as const) {
    for (const [k, row] of Object.entries(from[key])) {
      const dst = (into[key][k] ??= {});
      for (const [w, n] of Object.entries(row)) dst[w] = (dst[w] ?? 0) + n * scale;
    }
  }
}

// ---------------------------------------------------------------------------
// Smoothed n-gram model
// ---------------------------------------------------------------------------
export class Ngram {
  uni: Map<string, number>;
  bi: Map<string, Map<string, number>>;
  tri: Map<string, Map<string, number>>;
  ctx1 = new Map<string, number>();
  ctx2 = new Map<string, number>();
  N = 0;
  V: number;
  a2: number;
  a1: number;
  b: number;

  constructor(c: NgramCounts, a2: number, a1: number, b: number) {
    this.a2 = a2;
    this.a1 = a1;
    this.b = b;
    this.uni = new Map(Object.entries(c.uni));
    for (const n of this.uni.values()) this.N += n;
    this.V = this.uni.size + 1;
    const toMap = (r: Rec2, ctx: Map<string, number>) => {
      const m = new Map<string, Map<string, number>>();
      for (const [k, row] of Object.entries(r)) {
        const inner = new Map(Object.entries(row));
        let t = 0;
        for (const n of inner.values()) t += n;
        ctx.set(k, t);
        m.set(k, inner);
      }
      return m;
    };
    this.bi = toMap(c.bi, this.ctx1);
    this.tri = toMap(c.tri, this.ctx2);
  }

  p1(w: string) {
    return ((this.uni.get(w) ?? 0) + this.b) / (this.N + this.b * this.V);
  }
  p2(v: string, w: string) {
    const c = this.bi.get(v)?.get(w) ?? 0;
    return (c + this.a1 * this.p1(w)) / ((this.ctx1.get(v) ?? 0) + this.a1);
  }
  p3(u: string, v: string, w: string) {
    const k = u + ' ' + v;
    const c = this.tri.get(k)?.get(w) ?? 0;
    return (c + this.a2 * this.p2(v, w)) / ((this.ctx2.get(k) ?? 0) + this.a2);
  }
}

// ---------------------------------------------------------------------------
// Legibility features
// ---------------------------------------------------------------------------
const FUNC_END = new Set<Tag>(['D', 'P', 'C']);
const DOUBLE_BAD = new Set<Tag>(['D', 'P', 'C']);

/**
 * lines: model tokens per line (words + , : ; —). tagOf: word → coarse tag.
 * Returns [wordSLOR, posSLOR, worstLinePosSLOR, violations].
 */
export function legibilityFeatures(
  words: Ngram,
  pos: Ngram,
  lines: string[][],
  tagOf: (w: string) => Tag,
): number[] {
  let u = BOS, v = BOS, tu = BOS, tv = BOS;
  let wSlor = 0, pSlor = 0, n = 0;
  let worst = Infinity, violations = 0, verbs = 0;

  for (const line of lines) {
    let lineP = 0, lineN = 0, hasNominal = false;
    let prevTag: Tag | null = null;
    for (const w of line) {
      const t = tagOfPunct(w) ?? tagOf(w);
      wSlor += Math.log(words.p3(u, v, w)) - Math.log(words.p1(w));
      const lp = Math.log(pos.p3(tu, tv, t)) - Math.log(pos.p1(t));
      pSlor += lp;
      lineP += lp;
      n++;
      lineN++;
      if (t === 'N' || t === 'PRO') hasNominal = true;
      if (t === 'V') verbs++;
      if (prevTag && prevTag === t && DOUBLE_BAD.has(t)) violations++;
      prevTag = t;
      u = v; v = w; tu = tv; tv = t;
    }
    if (lineN) worst = Math.min(worst, lineP / lineN);
    if (!hasNominal) violations++;
    const lastWord = [...line].reverse().find(isWord);
    if (lastWord && FUNC_END.has(tagOf(lastWord))) violations++;
  }
  if (verbs === 0) violations++;
  n = Math.max(n, 1);
  return [wSlor / n, pSlor / n, worst === Infinity ? 0 : worst, violations];
}

export type Legibility = { mean: number[]; std: number[]; w: number[]; b: number };

export function legibility(L: Legibility, f: number[]): number {
  let z = L.b;
  for (let i = 0; i < f.length; i++) z += L.w[i] * ((f[i] - L.mean[i]) / L.std[i]);
  return 1 / (1 + Math.exp(-z));
}

// ---------------------------------------------------------------------------
// Serialized model
// ---------------------------------------------------------------------------
export type MuseModelJSON = {
  words: NgramCounts;
  tags: NgramCounts;
  lexicon: Record<string, Tag>;
  content: string[];
  copyGrams: string[];
  legibility: Legibility;
  params: { a2: number; a1: number; b: number };
  sources: string[];
};

export const COPY_WINDOW = 5;
export const TAG_PARAMS = { a2: 0.8, a1: 1.0, b: 0.5 };
