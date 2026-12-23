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
    'myself himself itself one there here his him her hers us shall may might more most such any some ' +
    'other every also upon thus therefore though whom whose where while without within since both made ' +
    'let yet like nothing yourselves ourselves themselves herself yourself said say says make makes thing things ' +
    'way well much many again ever never always').split(' '),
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
// Co-occurrence (for meaning): content words within a few words of each other
// ---------------------------------------------------------------------------
export type Cooc = Record<string, Rec>;
export const COOC_WINDOW = 4;

export const isContent = (w: string) => isWord(w) && w.length > 2 && !STOP.has(w.toLowerCase());

export function addCooc(c: Cooc, sent: string[], weight = 1) {
  const ws = sent.filter(isWord).map((w) => w.toLowerCase());
  for (let i = 0; i < ws.length; i++) {
    if (!isContent(ws[i])) continue;
    for (let j = Math.max(0, i - COOC_WINDOW); j <= Math.min(ws.length - 1, i + COOC_WINDOW); j++) {
      if (j === i || !isContent(ws[j])) continue;
      (c[ws[i]] ??= {})[ws[j]] = (c[ws[i]][ws[j]] ?? 0) + weight;
    }
  }
}

export function mergeCooc(into: Cooc, from: Cooc, scale = 1) {
  for (const [w, row] of Object.entries(from)) {
    const dst = (into[w] ??= {});
    for (const [c, n] of Object.entries(row)) dst[c] = (dst[c] ?? 0) + n * scale;
  }
}

// ---------------------------------------------------------------------------
// Word vectors (packed int8, unit length) and cosine
// ---------------------------------------------------------------------------
export type VectorsJSON = { dim: number; words: string[]; data: string };

export function unpackVectors(v: VectorsJSON): Map<string, Float32Array> {
  const bin = typeof atob === 'function' ? atob(v.data) : Buffer.from(v.data, 'base64').toString('binary');
  const out = new Map<string, Float32Array>();
  v.words.forEach((w, i) => {
    const a = new Float32Array(v.dim);
    let n = 0;
    for (let d = 0; d < v.dim; d++) {
      const b = bin.charCodeAt(i * v.dim + d);
      a[d] = (b > 127 ? b - 256 : b) / 127;
      n += a[d] * a[d];
    }
    n = Math.sqrt(n) || 1;
    for (let d = 0; d < v.dim; d++) a[d] /= n;
    out.set(w, a);
  });
  return out;
}

export function cos(a: Float32Array, b: Float32Array) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** Mean of the unit vectors of the content words found; null if none. */
export function centroid(vecs: Map<string, Float32Array>, words: string[]): Float32Array | null {
  let out: Float32Array | null = null;
  let k = 0;
  for (const w of words) {
    const v = vecs.get(w.toLowerCase());
    if (!v) continue;
    out ??= new Float32Array(v.length);
    for (let i = 0; i < v.length; i++) out[i] += v[i];
    k++;
  }
  if (!out) return null;
  let n = 0;
  for (let i = 0; i < out.length; i++) n += out[i] * out[i];
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < out.length; i++) out[i] /= n;
  return out;
}

/** How tightly the content words hang together: mean pairwise cosine. */
export function coherence(vecs: Map<string, Float32Array>, words: string[]): number | null {
  const vs = [...new Set(words.map((w) => w.toLowerCase()))].map((w) => vecs.get(w)).filter(Boolean) as Float32Array[];
  if (vs.length < 2) return null;
  let s = 0, k = 0;
  for (let i = 0; i < vs.length; i++) for (let j = i + 1; j < vs.length; j++) { s += cos(vs[i], vs[j]); k++; }
  return s / k;
}

// ---------------------------------------------------------------------------
// Sound (CMU Pronouncing Dictionary phones, e.g. "S AY1 L AH0 N S")
// ---------------------------------------------------------------------------
export type Sound = {
  first: string | null; // first consonant phone, for alliteration
  stressed: string[]; // vowels of stressed syllables, for assonance
  rime: string | null; // last stressed vowel onward, for line-end echoes
  stress: number[]; // per syllable: 1 stressed, 0 not
};

const VOWEL = /^[AEIOU]/;

export function soundFromPhones(phones: string, functionWord: boolean): Sound {
  const ph = phones.split(' ');
  const stress: number[] = [];
  const stressed: string[] = [];
  let lastStressAt = -1;
  ph.forEach((p, i) => {
    if (!VOWEL.test(p)) return;
    const s = /[12]$/.test(p) ? 1 : 0;
    stress.push(s);
    if (s) { stressed.push(p.replace(/\d/, '')); lastStressAt = i; }
  });
  if (functionWord && stress.length === 1) stress[0] = 0; // "the", "of": unstressed in speech
  if (lastStressAt < 0) lastStressAt = ph.findIndex((p) => VOWEL.test(p));
  return {
    first: VOWEL.test(ph[0]) ? null : ph[0],
    stressed,
    rime: lastStressAt >= 0 ? ph.slice(lastStressAt).join(' ').replace(/\d/g, '') : null,
    stress,
  };
}

/** For words the dictionary doesn't know: a rough guess from spelling
 * (first consonant sound and syllable count; vowels are left alone). */
const ONSET: [RegExp, string][] = [
  [/^ch/, 'CH'], [/^sh/, 'SH'], [/^th/, 'TH'], [/^ph/, 'F'], [/^wh/, 'W'], [/^kn/, 'N'], [/^wr/, 'R'],
  [/^c[eiy]/, 'S'], [/^[cq]/, 'K'], [/^j/, 'JH'], [/^h/, 'HH'], [/^x/, 'Z'],
];
export function soundFromSpelling(w: string): Sound {
  const word = w.toLowerCase().replace(/[^a-z]/g, '');
  const groups = word.replace(/e$/, '').match(/[aeiouy]+/g) ?? ['a'];
  let first: string | null = null;
  if (/^[^aeiou]/.test(word)) {
    first = ONSET.find(([re]) => re.test(word))?.[1] ?? word[0].toUpperCase();
  }
  return { first, stressed: [], rime: null, stress: groups.map((_, i) => (i === 0 ? 1 : 0)) };
}

export const SOUND_FEATURES = ['alliteration', 'assonance', 'line-echo', 'stress-clash', 'stress-lapse'];

/** How the lines sound: alliteration, assonance, end-echoes, and stress rhythm. */
export function soundFeatures(lines: string[][], soundOf: (w: string) => Sound): number[] {
  let allit = 0, asson = 0, pairs = 0, contentN = 0, clash = 0, lapse = 0, syl = 0;
  const ends: (string | null)[] = [];
  for (const line of lines) {
    const ws = line.filter(isWord);
    const content = ws.filter(isContent).map(soundOf);
    contentN += content.length;
    for (let i = 1; i < content.length; i++) {
      pairs++;
      if (content[i].first && content[i].first === content[i - 1].first) allit++;
    }
    const vowels = new Map<string, number>();
    for (const s of content) for (const v of s.stressed) vowels.set(v, (vowels.get(v) ?? 0) + 1);
    for (const k of vowels.values()) asson += k - 1;
    // rhythm across the whole line
    const st = ws.flatMap((w) => soundOf(w).stress);
    syl += st.length;
    let run0 = 0;
    st.forEach((s, i) => {
      if (s && st[i - 1]) clash++;
      if (!s) { run0++; if (run0 === 3) lapse++; } else run0 = 0;
    });
    const last = [...ws].reverse().find(isContent) ?? ws[ws.length - 1];
    ends.push(last ? soundOf(last).rime : null);
  }
  let echo = 0;
  for (let i = 0; i < ends.length; i++) for (let j = i + 1; j < ends.length; j++) {
    const a = ends[i], b = ends[j];
    if (a && b && a.split(' ')[0] === b.split(' ')[0]) echo++;
  }
  return [
    allit / Math.max(pairs, 1),
    asson / Math.max(contentN, 1),
    echo / 3,
    clash / Math.max(syl, 1),
    lapse / Math.max(syl, 1),
  ];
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
  vectors: VectorsJSON;
  skeletons: Skeleton[];
  judge?: Legibility;
  phones: Record<string, string>;
  infl: Record<string, string>;
  forms: Record<string, string[]>;
  sound: { w: number[]; mean: number; std: number };
  sense: { mean: number; std: number };
  sources: string[];
};

/** A real clause whose grammar the template engine borrows. f: 1 = from your fragments. */
export type Skeleton = { t: string[]; g: Tag[]; f: 0 | 1 };

export const COPY_WINDOW = 5;
export const TAG_PARAMS = { a2: 0.8, a1: 1.0, b: 0.5 };
