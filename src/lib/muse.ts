/**
 * Stochastic Muse — browser engine.
 *
 *   "The generator should be abundant. The scorer should be cruel."
 *
 *  1. Model: hierarchical Dirichlet n-grams over words (see muse-core.ts),
 *     trained on /fragments plus statistics from the commonplace books.
 *  2. Pressure: the six words are steered in with additive log-biases
 *     (BOLT-style). Unknown words borrow the context of a "proxy" word with a
 *     similar shape and part of speech, and are swapped in on output.
 *  3. Abundance: several hundred candidate poems, each one walk broken into
 *     three lines (image / turn / close).
 *  4. Cruelty: coverage of the six words, a legibility model (SLOR over words
 *     and parts of speech), and a hard penalty for copying five words in a
 *     row from the fragments.
 */
import {
  BOS, BREAKS, COPY_WINDOW, EOS, Ngram, STOP, TAG_PARAMS, isWord, legibility, legibilityFeatures, mulberry32,
  type MuseModelJSON, type Tag,
} from './muse-core.ts';

export { mulberry32 };

const CFG = {
  userBias: 2.6,
  candidates: 500,
  lines: [
    { min: 5, max: 9 },
    { min: 4, max: 8 },
    { min: 2, max: 6 },
  ],
  minLegibility: 0.5,
  temperature: 0.35,
};

export type MuseModel = {
  W: Ngram;
  T: Ngram;
  lexicon: Record<string, Tag>;
  vocab: string[];
  content: string[];
  copy: Set<string>;
  json: MuseModelJSON;
};

export function hydrate(json: MuseModelJSON): MuseModel {
  const { a2, a1, b } = json.params;
  const W = new Ngram(json.words, a2, a1, b);
  return {
    W,
    T: new Ngram(json.tags, TAG_PARAMS.a2, TAG_PARAMS.a1, TAG_PARAMS.b),
    lexicon: json.lexicon,
    vocab: [...W.uni.keys()].filter((w) => w !== EOS && w !== BOS),
    content: json.content,
    copy: new Set(json.copyGrams),
    json,
  };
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

function assignProxies(m: MuseModel, words: string[], rand: () => number) {
  const proxyOf = new Map<string, string>();
  for (const w of words) {
    if (m.W.uni.has(w)) {
      proxyOf.set(w, w);
      continue;
    }
    const shape = shapeOf(w);
    // a guess at part of speech from shape: -ly adverbs, -ed/-ing verbs, else nouns/adjectives
    const want: Tag[] = shape === 'ly' ? ['ADV'] : shape === 'ed' || shape === 'ing' ? ['V', 'ADJ'] : ['N', 'ADJ'];
    const free = (c: string) => !proxyOf.has(c);
    let pool = m.content.filter((c) => free(c) && shapeOf(c) === shape && want.includes(m.lexicon[c]));
    if (pool.length < 3) pool = m.content.filter((c) => free(c) && want.includes(m.lexicon[c]));
    if (pool.length < 3) pool = m.content.filter(free);
    const pick = pool[Math.floor(rand() * Math.min(pool.length, 600))];
    if (pick) proxyOf.set(pick, w);
  }
  return proxyOf;
}

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------
type Candidate = { model: string[][]; shown: string[][] };

function sampleNext(
  m: MuseModel, u: string, v: string,
  proxyOf: Map<string, string>, usedDisplay: Set<string>, rand: () => number,
): string {
  const afterInput = proxyOf.has(v);
  const cands = new Set<string>();
  m.W.tri.get(u + ' ' + v)?.forEach((_, w) => cands.add(w));
  m.W.bi.get(v)?.forEach((_, w) => cands.add(w));
  proxyOf.forEach((_, w) => cands.add(w));
  for (let i = 0; i < 6; i++) cands.add(m.vocab[Math.floor(rand() * m.vocab.length)]);

  const ws: string[] = [], ps: number[] = [];
  let Z = 0;
  for (const w of cands) {
    if (w === BOS) continue;
    let p = m.W.p3(u, v, w);
    const d = proxyOf.get(w);
    if (d && !usedDisplay.has(d)) p *= Math.exp(afterInput ? -1 : CFG.userBias);
    ws.push(w); ps.push(p); Z += p;
  }
  let r = rand() * Z;
  for (let i = 0; i < ws.length; i++) {
    r -= ps[i];
    if (r <= 0) return ws[i];
  }
  return ws[ws.length - 1];
}

function trimEnd(line: string[]) {
  const l = [...line];
  while (l.length > 2 && (BREAKS.has(l[l.length - 1]) || STOP.has(l[l.length - 1].toLowerCase()))) l.pop();
  while (l.length && BREAKS.has(l[l.length - 1])) l.pop();
  return l;
}

function generateOne(m: MuseModel, proxyOf: Map<string, string>, rand: () => number): Candidate | null {
  const model: string[][] = [[], [], []];
  const usedDisplay = new Set<string>();
  let u = BOS, v = BOS, li = 0, steps = 0;

  while (li < 3 && steps++ < 60) {
    const w = sampleNext(m, u, v, proxyOf, usedDisplay, rand);
    const line = model[li];
    const { min, max } = CFG.lines[li];
    const wordsInLine = line.filter(isWord).length;

    if (w === EOS) {
      if (wordsInLine >= min) li++;
      u = BOS; v = BOS;
      continue;
    }
    if (w === '?' && line.length === 0) {
      if (li > 0) model[li - 1].push('?');
      u = BOS; v = BOS;
      continue;
    }
    if (BREAKS.has(w)) {
      if (wordsInLine >= min && li < 2) li++;
      else if (wordsInLine > 0 && !BREAKS.has(line[line.length - 1])) line.push(w);
      u = v; v = w;
      continue;
    }
    usedDisplay.add(proxyOf.get(w) ?? w);
    line.push(w);
    u = v; v = w;
    if (wordsInLine + 1 >= max) li++;
  }
  const trimmed = model.map((l, i) => (i === 2 ? trimEnd(l) : l));
  if (trimmed.some((l) => l.filter(isWord).length === 0)) return null;
  return { model: trimmed, shown: trimmed.map((l) => l.map((w) => proxyOf.get(w) ?? w)) };
}

// ---------------------------------------------------------------------------
// Scoring
// ---------------------------------------------------------------------------
function score(m: MuseModel, c: Candidate, inputs: string[], proxyOf: Map<string, string>) {
  const shown = c.shown.flat().filter(isWord).map((w) => w.toLowerCase());
  let s = 0;

  const present = new Set(inputs.filter((w) => shown.includes(w)));
  s += 4 * present.size;
  if (present.size < Math.min(3, inputs.length)) s -= 15;

  // legibility, judged on the model's own tokens (proxies, not your words)
  const tagOf = (w: string): Tag => m.lexicon[w] ?? 'N';
  const leg = legibility(m.json.legibility, legibilityFeatures(m.W, m.T, c.model, tagOf));
  s += 8 * leg;
  if (leg < CFG.minLegibility) s -= 10;

  let copied = 0;
  for (let i = 0; i + COPY_WINDOW <= shown.length; i++) {
    if (m.copy.has(shown.slice(i, i + COPY_WINDOW).join(' '))) copied++;
  }
  s -= 6 * copied;

  for (let i = 1; i < shown.length; i++) {
    if (inputs.includes(shown[i]) && inputs.includes(shown[i - 1])) s -= 5;
  }

  const seen = new Map<string, number>();
  for (const w of shown) if (!STOP.has(w)) seen.set(w, (seen.get(w) ?? 0) + 1);
  for (const k of seen.values()) if (k > 1) s -= 2 * (k - 1);

  for (const l of c.shown) {
    const last = [...l].reverse().find(isWord)?.toLowerCase();
    if (last && STOP.has(last)) s -= 5;
  }
  return { s, leg };
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
export type MusePoem = { lines: string[]; seed: number; legibility: number | null };

function render(line: string[], last: boolean): string {
  line = line.map((w, i) => {
    const next = line[i + 1];
    if ((w === 'a' || w === 'an') && next && isWord(next)) return /^[aeiou]/i.test(next) && !/^(u[nr]i|eu|one)/i.test(next) ? 'an' : 'a';
    return w;
  });
  let out = '';
  for (const t of line) out += (out && !BREAKS.has(t) && t !== '?' ? ' ' : '') + t;
  if (last) out = out.replace(/[,:;—]+$/, '');
  return out.trim();
}

export function compose(m: MuseModel, rawWords: string[], seed: number): MusePoem {
  const inputs = [...new Set(rawWords.map(normalizeInput).filter(Boolean))];
  if (inputs.length === 0) {
    return { lines: ['give me words', 'and I will give you', 'something back'], seed, legibility: null };
  }
  const rand = mulberry32(seed);
  const proxyOf = assignProxies(m, inputs, rand);

  const scored: { c: Candidate; s: number; leg: number }[] = [];
  for (let i = 0; i < CFG.candidates; i++) {
    const c = generateOne(m, proxyOf, rand);
    if (c) scored.push({ c, ...score(m, c, inputs, proxyOf) });
  }
  scored.sort((a, b) => b.s - a.s);

  const top = scored.slice(0, 12);
  if (!top.length) return { lines: ['the machine', 'was quiet', 'try again'], seed, legibility: null };
  const best = top[0].s;
  const weights = top.map((x) => Math.exp((x.s - best) / CFG.temperature));
  let r = rand() * weights.reduce((a, b) => a + b, 0);
  let chosen = top[0];
  for (let i = 0; i < top.length; i++) {
    r -= weights[i];
    if (r <= 0) { chosen = top[i]; break; }
  }
  return {
    lines: chosen.c.shown.map((l, i) => render(l, i === 2)),
    seed,
    legibility: chosen.leg,
  };
}
