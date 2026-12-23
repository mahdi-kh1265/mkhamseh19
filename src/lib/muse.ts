/**
 * Stochastic Muse — browser engine.
 *
 * A small port of the design in the stochastic-muse repo:
 *   "The generator should be abundant. The scorer should be cruel."
 *
 *  1. Model: a hierarchical Dirichlet n-gram model (MacKay & Peto, 1995).
 *     Each trigram distribution has a Dirichlet prior centred on the bigram
 *     distribution, whose prior is centred on the unigram distribution, whose
 *     prior is uniform. Sampling uses the posterior predictive:
 *       P(w|u,v) = (c(u,v,w) + a2 * P(w|v)) / (c(u,v) + a2)
 *       P(w|v)   = (c(v,w)   + a1 * P(w))   / (c(v)   + a1)
 *       P(w)     = (c(w)     + b)          / (N      + b*V)
 *  2. Pressure: the six words are steered in with additive log-biases
 *     (BOLT-style). Words the corpus has never seen borrow the context of a
 *     "proxy" word of a similar shape and are swapped in on output.
 *  3. Abundance: a few hundred candidate poems, each a single walk broken
 *     into three lines (image / turn / close).
 *  4. Cruelty: an energy-style score — coverage of the six words, fluency
 *     under the unbiased model, and a hard penalty for copying any run of
 *     five words straight out of the corpus.
 *
 * Trained only on the fragments already published on this site.
 */

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------
const CFG = {
  a2: 1.6, // trigram concentration (higher = more mixing, less copying)
  a1: 2.2, // bigram concentration
  b: 0.5, // unigram pseudo-count
  userBias: 1.8, // log-bias toward unused input words
  candidates: 600,
  copyWindow: 5, // n words copied verbatim from the corpus = plagiarism
  lines: [
    { min: 5, max: 9 }, // image
    { min: 4, max: 8 }, // turn
    { min: 2, max: 6 }, // close
  ],
  temperature: 0.35, // choosing among the best-scored poems
};

const BOS = '<s>';
const EOS = '</s>';
const BREAKS = new Set([',', ':', ';', '—']);
const STOP = new Set(
  ('a an the and or but of to in on at by for from with as is am are was were be been ' +
    'i my me you your he she it its we our they their them this that these those ' +
    'not no so if than then into out up do does did have has had will would can could ' +
    'must should what who which when why how all each even just only too very own ' +
    'myself himself itself one there here').split(' '),
);

// ---------------------------------------------------------------------------
// RNG (seeded, so each poem has a number)
// ---------------------------------------------------------------------------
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

const isWord = (t: string) => /[a-zA-ZÀ-ÿ]/.test(t);

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------
type Counts = Map<string, Map<string, number>>;

export type MuseModel = {
  uni: Map<string, number>;
  N: number;
  bi: Counts;
  tri: Counts;
  ctx1: Map<string, number>;
  ctx2: Map<string, number>;
  vocab: string[];
  content: string[]; // frequent content words, for proxies
  copyGrams: Set<string>;
};

function bump(m: Counts, k: string, w: string) {
  let inner = m.get(k);
  if (!inner) m.set(k, (inner = new Map()));
  inner.set(w, (inner.get(w) ?? 0) + 1);
}

export function train(texts: string[]): MuseModel {
  const uni = new Map<string, number>();
  const bi: Counts = new Map();
  const tri: Counts = new Map();
  const ctx1 = new Map<string, number>();
  const ctx2 = new Map<string, number>();
  const copyGrams = new Set<string>();
  let N = 0;

  for (const text of texts) {
    for (const sent of tokenize(text)) {
      const seq = [BOS, BOS, ...sent, EOS];
      for (let i = 2; i < seq.length; i++) {
        const u = seq[i - 2], v = seq[i - 1], w = seq[i];
        uni.set(w, (uni.get(w) ?? 0) + 1);
        N++;
        bump(bi, v, w);
        ctx1.set(v, (ctx1.get(v) ?? 0) + 1);
        bump(tri, u + ' ' + v, w);
        ctx2.set(u + ' ' + v, (ctx2.get(u + ' ' + v) ?? 0) + 1);
      }
      const words = sent.filter(isWord).map((w) => w.toLowerCase());
      for (let i = 0; i + CFG.copyWindow <= words.length; i++) {
        copyGrams.add(words.slice(i, i + CFG.copyWindow).join(' '));
      }
    }
  }

  const vocab = [...uni.keys()].filter((w) => w !== EOS);
  const content = vocab
    .filter((w) => isWord(w) && !STOP.has(w.toLowerCase()) && w.length > 2)
    .filter((w) => (uni.get(w) ?? 0) >= 2);

  return { uni, N, bi, tri, ctx1, ctx2, vocab, content, copyGrams };
}

function pUni(m: MuseModel, w: string) {
  return ((m.uni.get(w) ?? 0) + CFG.b) / (m.N + CFG.b * (m.vocab.length + 1));
}
function pBi(m: MuseModel, v: string, w: string) {
  const c = m.bi.get(v)?.get(w) ?? 0;
  return (c + CFG.a1 * pUni(m, w)) / ((m.ctx1.get(v) ?? 0) + CFG.a1);
}
function pTri(m: MuseModel, u: string, v: string, w: string) {
  const k = u + ' ' + v;
  const c = m.tri.get(k)?.get(w) ?? 0;
  return (c + CFG.a2 * pBi(m, v, w)) / ((m.ctx2.get(k) ?? 0) + CFG.a2);
}

// ---------------------------------------------------------------------------
// Input words → proxies
// ---------------------------------------------------------------------------
function shapeOf(w: string) {
  if (/ing$/.test(w)) return 'ing';
  if (/ed$/.test(w)) return 'ed';
  if (/ly$/.test(w)) return 'ly';
  if (/[^s]s$/.test(w)) return 's';
  return 'base';
}

function normalizeInput(raw: string): string {
  return raw.trim().split(/\s+/)[0]?.replace(/[^a-zA-ZÀ-ÿ'-]/g, '').toLowerCase() ?? '';
}

/** Maps each corpus token the walk can use → the input word it stands for. */
function assignProxies(m: MuseModel, words: string[], rand: () => number) {
  const proxyOf = new Map<string, string>(); // corpus token → display word
  const used = new Set<string>();
  for (const w of words) {
    if (m.uni.has(w)) {
      proxyOf.set(w, w);
      used.add(w);
      continue;
    }
    const shape = shapeOf(w);
    let pool = m.content.filter((c) => shapeOf(c) === shape && !used.has(c) && !proxyOf.has(c));
    if (pool.length < 3) pool = m.content.filter((c) => !used.has(c) && !proxyOf.has(c));
    const pick = pool[Math.floor(rand() * pool.length)];
    if (pick) {
      proxyOf.set(pick, w);
      used.add(pick);
    }
  }
  return proxyOf;
}

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------
type Candidate = { lines: string[][]; tokens: string[]; logp: number };

function sampleNext(
  m: MuseModel,
  u: string,
  v: string,
  proxyOf: Map<string, string>,
  usedDisplay: Set<string>,
  rand: () => number,
): string {
  const afterInput = proxyOf.has(v);
  const cands = new Set<string>();
  m.tri.get(u + ' ' + v)?.forEach((_, w) => cands.add(w));
  m.bi.get(v)?.forEach((_, w) => cands.add(w));
  proxyOf.forEach((_, w) => cands.add(w));
  for (let i = 0; i < 6; i++) cands.add(m.vocab[Math.floor(rand() * m.vocab.length)]);

  const ws: string[] = [];
  const ps: number[] = [];
  let Z = 0;
  for (const w of cands) {
    let p = pTri(m, u, v, w);
    const d = proxyOf.get(w);
    if (d && !usedDisplay.has(d)) p *= Math.exp(afterInput ? -1 : CFG.userBias);
    ws.push(w);
    ps.push(p);
    Z += p;
  }
  let r = rand() * Z;
  for (let i = 0; i < ws.length; i++) {
    r -= ps[i];
    if (r <= 0) return ws[i];
  }
  return ws[ws.length - 1];
}

function generateOne(m: MuseModel, proxyOf: Map<string, string>, rand: () => number): Candidate | null {
  const lines: string[][] = [[], [], []];
  const tokens: string[] = [];
  const usedDisplay = new Set<string>();
  let u = BOS, v = BOS, logp = 0, li = 0, steps = 0;

  while (li < 3 && steps++ < 60) {
    const w = sampleNext(m, u, v, proxyOf, usedDisplay, rand);
    logp += Math.log(pTri(m, u, v, w));
    const line = lines[li];
    const { min, max } = CFG.lines[li];
    const wordsInLine = line.filter(isWord).length;

    if (w === EOS) {
      if (wordsInLine >= min) { li++; }
      u = BOS; v = BOS;
      continue;
    }
    if (BREAKS.has(w)) {
      if (wordsInLine >= min && li < 2) { li++; }
      else if (wordsInLine > 0 && !BREAKS.has(line[line.length - 1])) line.push(w);
      u = v; v = w;
      continue;
    }
    const display = proxyOf.get(w) ?? w;
    usedDisplay.add(display);
    line.push(display);
    tokens.push(display);
    u = v; v = w;
    if (wordsInLine + 1 >= max) li++;
  }
  if (lines.some((l) => l.filter(isWord).length === 0)) return null;
  return { lines, tokens, logp };
}

// ---------------------------------------------------------------------------
// Scoring (the cruel part)
// ---------------------------------------------------------------------------
function score(m: MuseModel, c: Candidate, inputs: string[]): number {
  const words = c.tokens.filter(isWord).map((w) => w.toLowerCase());
  const n = Math.max(words.length, 1);
  let s = 0;

  // coverage of the six words
  const present = new Set(inputs.filter((w) => words.includes(w)));
  const need = Math.min(3, inputs.length);
  s += 3 * present.size;
  if (present.size < need) s -= 12;

  // fluency under the unbiased model, per token
  s += 1.2 * (c.logp / n);

  // plagiarism: any five consecutive corpus words
  let copied = 0;
  for (let i = 0; i + CFG.copyWindow <= words.length; i++) {
    if (m.copyGrams.has(words.slice(i, i + CFG.copyWindow).join(' '))) copied++;
  }
  s -= 6 * copied;

  // input words crowding each other
  for (let i = 1; i < words.length; i++) {
    if (inputs.includes(words[i]) && inputs.includes(words[i - 1])) s -= 5;
  }

  // repetition of content words
  const seen = new Map<string, number>();
  for (const w of words) if (!STOP.has(w)) seen.set(w, (seen.get(w) ?? 0) + 1);
  for (const k of seen.values()) if (k > 1) s -= 2 * (k - 1);

  // lines shouldn't end on a little word
  for (const l of c.lines) {
    const last = [...l].reverse().find(isWord)?.toLowerCase();
    if (last && STOP.has(last)) s -= 5;
  }
  return s;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
export type MusePoem = { lines: string[]; seed: number };

function render(line: string[], last: boolean): string {
  line = [...line];
  while (line.length > 2 && (BREAKS.has(line[line.length - 1]) || STOP.has(line[line.length - 1].toLowerCase()))) line.pop();
  let out = '';
  for (const t of line) out += (out && !BREAKS.has(t) && t !== '?' ? ' ' : '') + t;
  out = out.replace(/\s+—/g, ' —');
  if (last) out = out.replace(/[,:;—]+$/, '');
  return out.trim();
}

export function compose(model: MuseModel, rawWords: string[], seed: number): MusePoem {
  const inputs = [...new Set(rawWords.map(normalizeInput).filter(Boolean))];
  if (inputs.length === 0) {
    return { lines: ['give me words', 'and I will give you', 'something back'], seed };
  }
  const rand = mulberry32(seed);
  const proxyOf = assignProxies(model, inputs, rand);

  const scored: { c: Candidate; s: number }[] = [];
  for (let i = 0; i < CFG.candidates; i++) {
    const c = generateOne(model, proxyOf, rand);
    if (c) scored.push({ c, s: score(model, c, inputs) });
  }
  scored.sort((a, b) => b.s - a.s);

  // choose among the best with a little heat, so it's never quite deterministic
  const top = scored.slice(0, 12);
  const best = top[0]?.s ?? 0;
  const weights = top.map((x) => Math.exp((x.s - best) / CFG.temperature));
  let r = rand() * weights.reduce((a, b) => a + b, 0);
  let chosen = top[0];
  for (let i = 0; i < top.length; i++) {
    r -= weights[i];
    if (r <= 0) { chosen = top[i]; break; }
  }
  if (!chosen) return { lines: ['the machine', 'was quiet', 'try again'], seed };
  return { lines: chosen.c.lines.map((l, i) => render(l, i === 2)), seed };
}
