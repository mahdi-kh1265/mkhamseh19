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
  BOS, BREAKS, COPY_WINDOW, EOS, Ngram, SOUND_FEATURES, STOP, TAG_PARAMS, soundFeatures, soundFromPhones,
  soundFromSpelling, tagOfPunct, type Sound, centroid, coherence, cos, isContent, isWord, legibility,
  legibilityFeatures, mulberry32, tokenize, unpackVectors,
  type MuseModelJSON, type Skeleton, type Tag,
} from './muse-core.ts';

export { mulberry32 };

const CFG = {
  userBias: 2.6,
  fieldBias: 2.2, // pull toward the meaning of the six words
  candidates: 140, // n-gram walks
  templates: 260, // borrowed-grammar lines
  lines: [
    { min: 5, max: 9 },
    { min: 4, max: 8 },
    { min: 2, max: 6 },
  ],
  minLegibility: 0.5,
  temperature: 0.35,
};

export type MuseModel = {
  next: Map<string, string[]>; // most likely continuations of each word
  W: Ngram;
  T: Ngram;
  lexicon: Record<string, Tag>;
  vocab: string[];
  content: string[];
  copy: Set<string>;
  vecs: Map<string, Float32Array>;
  skels: { s: Skeleton; v: Float32Array | null; n: number }[];
  byTagShape: Map<string, string[]>;
  soundOf: (w: string) => Sound;
  json: MuseModelJSON;
};

/** The meaning of the six words, used during one poem. */
type Field = { vec: Float32Array | null; sim: Map<string, number> };

export function hydrate(json: MuseModelJSON): MuseModel {
  const { a2, a1, b } = json.params;
  const W = new Ngram(json.words, a2, a1, b);
  const next = new Map<string, string[]>();
  for (const [v, row] of W.bi) {
    next.set(v, [...row.entries()].sort((a, b) => b[1] - a[1]).slice(0, 60).map(([w]) => w));
  }
  const vecs = unpackVectors(json.vectors);
  const byTagShape = new Map<string, string[]>();
  for (const w of vecs.keys()) {
    const t = json.lexicon[w];
    if (!t || !SLOT.has(t)) continue;
    for (const k of [t + ':' + shapeOf(w), t + ':*']) {
      if (!byTagShape.has(k)) byTagShape.set(k, []);
      byTagShape.get(k)!.push(w);
    }
  }
  return {
    next,
    W,
    T: new Ngram(json.tags, TAG_PARAMS.a2, TAG_PARAMS.a1, TAG_PARAMS.b),
    lexicon: json.lexicon,
    vocab: [...W.uni.keys()].filter((w) => w !== EOS && w !== BOS),
    content: json.content,
    copy: new Set(json.copyGrams),
    vecs,
    skels: json.skeletons.map((s) => ({ s, v: centroid(vecs, s.t.filter(isContent)), n: s.t.filter(isWord).length })),
    byTagShape,
    soundOf: (() => {
      const cache = new Map<string, Sound>();
      return (w: string) => {
        const lw = w.toLowerCase();
        let s = cache.get(lw);
        if (!s) {
          s = json.phones[lw] ? soundFromPhones(json.phones[lw], STOP.has(lw)) : soundFromSpelling(lw);
          cache.set(lw, s);
        }
        return s;
      };
    })(),
    json,
  };
}

/** 0..1: how much music the lines have, relative to your own (0.5 = as much as you usually do). */
export function soundScore(m: MuseModel, lines: string[][]): number {
  const f = soundFeatures(lines, m.soundOf);
  const music = f.reduce((a, v, i) => a + v * m.json.sound.w[i], 0);
  return 1 / (1 + Math.exp(-(music - m.json.sound.mean) / m.json.sound.std));
}

const SLOT = new Set<Tag>(['N', 'V', 'ADJ', 'ADV']);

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
  const known = centroid(m.vecs, words);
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
    // stand-ins come from the meaning neighbourhood of the words the muse does know
    if (known) {
      pool = pool
        .map((c) => [c, m.vecs.get(c) ? cos(m.vecs.get(c)!, known) : -1] as const)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 25)
        .map(([c]) => c);
    }
    const pick = pool[Math.floor(rand() * Math.min(pool.length, known ? 25 : 600))];
    if (pick) proxyOf.set(pick, w);
  }
  return proxyOf;
}

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------
type Candidate = {
  model: string[][]; shown: string[][]; tags?: Map<string, Tag>;
  placed?: Set<string>; // inputs that made it in (perhaps re-inflected)
  fit?: number; // how well the new words suit the slots they took (0..1)
};

// ---------------------------------------------------------------------------
// Inflection: fit a word to the form its slot needs
// ---------------------------------------------------------------------------
const VF = ['VB', 'VBZ', 'VBD', 'VBG', 'VBN'];
const AUX = new Set(['have', 'has', 'had', 'having', 'be', 'is', 'are', 'was', 'were', 'been', 'being', 'am', "'s", 'get', 'got']);

/** Number for a noun the muse has never seen, from spelling (alias, glass, crisis are singular). */
function guessNoun(w: string): { sing: string; pl: string; form: string } | null {
  if (!/^[a-z]{3,}$/.test(w)) return null;
  if (/(ss|us|is|as|os|ics)$/.test(w)) return { sing: w, pl: w + 'es', form: 'NN' };
  if (/ies$/.test(w)) return { sing: w.slice(0, -3) + 'y', pl: w, form: 'NNS' };
  if (/(ches|shes|xes|sses)$/.test(w)) return { sing: w.slice(0, -2), pl: w, form: 'NNS' };
  if (/s$/.test(w)) return { sing: w.slice(0, -1), pl: w, form: 'NNS' };
  if (/[^aeiou]y$/.test(w)) return { sing: w, pl: w.slice(0, -1) + 'ies', form: 'NN' };
  if (/(ch|sh|x|s|z)$/.test(w)) return { sing: w, pl: w + 'es', form: 'NN' };
  return { sing: w, pl: w + 's', form: 'NN' };
}

function lemmaOf(m: MuseModel, w: string, tag?: Tag): { lemma: string; form: string } | null {
  const lw = w.toLowerCase();
  const x = m.json.infl[lw];
  if (x) {
    const [lemma, form] = x.split('|');
    return { lemma, form };
  }
  if (tag === 'N' && !m.W.uni.has(w)) {
    const g = guessNoun(lw);
    if (g) {
      m.json.forms['n:' + g.sing] ??= [g.sing, g.pl];
      return { lemma: g.sing, form: g.form };
    }
  }
  return null;
}

/** What form does the word at line[i] have, in its sentence? */
function slotForm(m: MuseModel, line: string[], i: number): string | null {
  const x = lemmaOf(m, line[i]);
  if (!x) return null;
  if (x.form === 'VBD' || x.form === 'VBN') {
    const f = m.json.forms['v:' + x.lemma];
    if (f && f[2] === f[4]) {
      // "felt" could be either: an auxiliary just before it makes it a participle
      const before = line.slice(Math.max(0, i - 3), i).map((w) => w.toLowerCase());
      return before.some((w) => AUX.has(w)) ? 'VBN' : 'VBD';
    }
  }
  return x.form;
}

/** The word, in the given form; null if we don't know how. */
function inflect(m: MuseModel, w: string, tag: Tag, form: string | null): string | null {
  if (!form) return null;
  const x = lemmaOf(m, w, tag);
  if (!x) return null;
  if (x.form === form) return w;
  if (tag === 'V') {
    const f = m.json.forms['v:' + x.lemma];
    return f && VF.includes(form) ? f[VF.indexOf(form)] : null;
  }
  if (tag === 'N') {
    const f = m.json.forms['n:' + x.lemma];
    return f && (form === 'NN' || form === 'NNS') ? f[form === 'NN' ? 0 : 1] : null;
  }
  return null;
}

function sampleNext(
  m: MuseModel, u: string, v: string,
  proxyOf: Map<string, string>, usedDisplay: Set<string>, rand: () => number, field: Field,
): string {
  const afterInput = proxyOf.has(v);
  const cands = new Set<string>();
  m.W.tri.get(u + ' ' + v)?.forEach((_, w) => cands.add(w));
  m.next.get(v)?.forEach((w) => cands.add(w));
  proxyOf.forEach((_, w) => cands.add(w));
  for (let i = 0; i < 6; i++) cands.add(m.vocab[Math.floor(rand() * m.vocab.length)]);

  const ws: string[] = [], ps: number[] = [];
  let Z = 0;
  for (const w of cands) {
    if (w === BOS) continue;
    let p = m.W.p3(u, v, w);
    const d = proxyOf.get(w);
    if (d && !usedDisplay.has(d)) p *= Math.exp(afterInput ? -1 : CFG.userBias);
    else if (field.vec && isContent(w)) {
      let s = field.sim.get(w);
      if (s === undefined) {
        const wv = m.vecs.get(w.toLowerCase());
        s = wv ? cos(wv, field.vec) : 0;
        field.sim.set(w, s);
      }
      p *= Math.exp(CFG.fieldBias * Math.max(s, 0));
    }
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

function generateOne(m: MuseModel, proxyOf: Map<string, string>, rand: () => number, field: Field): Candidate | null {
  const model: string[][] = [[], [], []];
  const usedDisplay = new Set<string>();
  let u = BOS, v = BOS, li = 0, steps = 0;

  while (li < 3 && steps++ < 60) {
    const w = sampleNext(m, u, v, proxyOf, usedDisplay, rand, field);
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
  const trimmed = model.map(trimEnd);
  if (trimmed.some((l) => l.filter(isWord).length < 2)) return null;
  return { model: trimmed, shown: trimmed.map((l) => l.map((w) => proxyOf.get(w) ?? w)) };
}

// ---------------------------------------------------------------------------
// Borrowed grammar (after Toivanen et al. 2012): take real clauses, keep
// their function words and shape, put your words and their meaning
// neighbours into the content slots.
// ---------------------------------------------------------------------------
function inputTag(m: MuseModel, w: string): Tag {
  const t = m.lexicon[w];
  if (t && SLOT.has(t)) return t;
  const s = shapeOf(w);
  return s === 'ly' ? 'ADV' : s === 'ing' || s === 'ed' ? 'V' : 'N';
}

function weighted<T>(items: T[], weight: (x: T) => number, rand: () => number): T | undefined {
  let Z = 0;
  const ws = items.map((x) => (Z += weight(x), weight(x)));
  let r = rand() * Z;
  for (let i = 0; i < items.length; i++) if ((r -= ws[i]) <= 0) return items[i];
  return items[items.length - 1];
}

function generateTemplate(
  m: MuseModel, inputs: string[], rand: () => number, field: Field,
  neighbours: (tag: Tag, shape: string) => string[],
): Candidate | null {
  const roles: [number, number][] = [[4, 9], [3, 8], [2, 6]];
  const picked: Skeleton[] = [];
  for (const [lo, hi] of roles) {
    const pool: typeof m.skels = [];
    for (let k = 0; k < 40; k++) {
      const s = m.skels[Math.floor(rand() * m.skels.length)];
      if (s.n >= lo && s.n <= hi && !picked.includes(s.s)) pool.push(s);
    }
    const s = weighted(pool, (x) => (x.s.f ? 2 : 1) * Math.exp(3 * (x.v && field.vec ? cos(x.v, field.vec) : 0)), rand);
    if (!s) return null;
    picked.push(s.s);
  }

  const lines = picked.map((s) => [...s.t]);
  const tags = new Map<string, Tag>();
  type Slot = { li: number; i: number; tag: Tag; shape: string; form: string | null; orig: string };
  const slots: Slot[] = [];
  picked.forEach((s, li) => s.t.forEach((w, i) => {
    if (SLOT.has(s.g[i]) && isContent(w)) {
      slots.push({ li, i, tag: s.g[i], shape: shapeOf(w), form: slotForm(m, s.t, i), orig: w.toLowerCase() });
    }
  }));
  const filled = new Set<string>();
  const changed = [0, 0, 0];
  const usedWords = new Set<string>();
  const placed = new Set<string>();
  const fits: number[] = [];
  // how well a word suits a slot: close in meaning to the word that was there
  // (the clause was built around that word, so its neighbours keep the sense)
  const suit = (w: string, s: Slot) => {
    const a = m.vecs.get(w.toLowerCase()), b = m.vecs.get(s.orig);
    return a && b ? Math.max(0, cos(a, b)) : 0.15;
  };
  // the word in the form this slot wants, or as-is if the slot shape already matches
  const fitTo = (w: string, s: Slot, tag: Tag) =>
    inflect(m, w, tag, s.form) ?? (shapeOf(w) === s.shape ? w : null);
  const put = (s: Slot, w: string, tag: Tag) => {
    fits.push(suit(w, s));
    lines[s.li][s.i] = w;
    tags.set(w, tag);
    filled.add(`${s.li}:${s.i}`);
    changed[s.li]++;
    usedWords.add(w);
  };

  // your words first, spread across the lines, each where it makes most sense
  const order = inputs.filter(isContent).sort(() => rand() - 0.5);
  for (const w of order) {
    const tag = inputTag(m, w);
    const open = slots
      .filter((s) => !filled.has(`${s.li}:${s.i}`) && s.tag === tag)
      .map((s) => ({ s, form: fitTo(w, s, tag) }))
      .filter((x): x is { s: Slot; form: string } => x.form !== null);
    if (!open.length) continue;
    const least = Math.min(...open.map((x) => changed[x.s.li]));
    const choices = open.filter((x) => changed[x.s.li] === least);
    const pick = weighted(choices, (x) => Math.exp(5 * suit(w, x.s)) * (x.form === w ? 4 : 1), rand)!;
    put(pick.s, pick.form, tag);
    placed.add(w);
  }

  // then let meaning leak into the rest
  for (const s of slots) {
    const key = `${s.li}:${s.i}`;
    if (filled.has(key)) continue;
    if (rand() > 0.5 && changed[s.li] > 0) continue;
    const pool = neighbours(s.tag, s.form ? '*' : s.shape)
      .map((w) => fitTo(w, s, s.tag))
      .filter((w): w is string => !!w && !usedWords.has(w))
      .slice(0, 30);
    if (!pool.length) continue;
    // among words that fit the meaning, lean toward ones that suit the slot,
    // and that chime with the line: same first sound, same stressed vowel
    const lineSounds = lines[s.li].filter(isContent).map(m.soundOf);
    const chime = (w: string) => {
      const ws = m.soundOf(w);
      let k = 1;
      if (ws.first && lineSounds.some((x) => x.first === ws.first)) k += 2;
      if (ws.stressed.some((v) => lineSounds.some((x) => x.stressed.includes(v)))) k += 1.5;
      return k * Math.exp(4 * suit(w, s));
    };
    put(s, weighted(pool, chime, rand)!, s.tag);
  }
  const fit = fits.length ? fits.reduce((a, b) => a + b, 0) / fits.length : 0;
  if (changed.some((c) => c === 0)) return null;
  return { model: lines, shown: lines, tags, placed, fit };
}

// ---------------------------------------------------------------------------
// The judge's view of a poem
// ---------------------------------------------------------------------------
// Grammar and style only. Word familiarity is deliberately left out: real
// unseen lines are always "unfamiliar", so a judge that sees it learns
// "strange = real" and pushes the muse toward safe phrases.
export const JUDGE_FEATURES = [
  'pos-slor', 'worst-line-pos', 'violations', 'pos-seams', 'worst-pos',
  'sense-dev', 'function-words', 'word-length', 'repeats',
  ...SOUND_FEATURES,
];

export function judgeFeatures(m: MuseModel, lines: string[][], tagOf: (w: string) => Tag): number[] {
  const [, posSlor, worstLine, violations] = legibilityFeatures(m.W, m.T, lines, tagOf);
  let tu = BOS, tv = BOS, worst = 0, seams = 0, n = 0;
  for (const w of lines.flat()) {
    const t = tagOfPunct(w) ?? tagOf(w);
    const s = Math.log(m.T.p3(tu, tv, t)) - Math.log(m.T.p1(t));
    if (s < worst) worst = s;
    // a grammatical seam: this part of speech never follows that one
    if (!(m.T.tri.get(tu + ' ' + tv)?.get(t))) seams++;
    n++;
    tu = tv; tv = t;
  }
  const words = lines.flat().filter(isWord).map((w) => w.toLowerCase());
  const content = words.filter(isContent);
  const coh = coherence(m.vecs, content);
  const z = coh === null ? 0 : (coh - m.json.sense.mean) / m.json.sense.std;
  const counts = new Map<string, number>();
  for (const w of content) counts.set(w, (counts.get(w) ?? 0) + 1);
  let repeats = 0;
  for (const k of counts.values()) repeats += k - 1;
  return [
    posSlor, worstLine, violations,
    seams / Math.max(n, 1),
    worst,
    z * z,
    words.filter((w) => STOP.has(w)).length / Math.max(words.length, 1),
    content.reduce((a, w) => a + w.length, 0) / Math.max(content.length, 1),
    repeats,
    ...soundFeatures(lines, m.soundOf),
  ];
}

// ---------------------------------------------------------------------------
// Scoring
// ---------------------------------------------------------------------------
function score(m: MuseModel, c: Candidate, inputs: string[], field: Field) {
  const shown = c.shown.flat().filter(isWord).map((w) => w.toLowerCase());
  let s = 0;

  const present = c.placed ?? new Set(inputs.filter((w) => shown.includes(w)));
  s += 4 * present.size;
  if (present.size < Math.min(3, inputs.length)) s -= 15;

  // legibility, judged on the model's own tokens (proxies, not your words)
  const tagOf = (w: string): Tag => c.tags?.get(w) ?? m.lexicon[w] ?? 'N';
  // the judge (if trained) asks: does this read like a real line? otherwise, the simpler legibility check
  const leg = m.json.judge
    ? legibility(m.json.judge, judgeFeatures(m, c.model, tagOf))
    : legibility(m.json.legibility, legibilityFeatures(m.W, m.T, c.model, tagOf));
  s += (m.json.judge ? 12 : 8) * leg;
  if (leg < (m.json.judge ? 0.25 : CFG.minLegibility)) s -= 10;

  // sense: do the content words hang together about as tightly as yours do?
  // (a band, not a maximum: too tight is cliché, too loose is noise)
  const content = c.model.flat().filter(isContent);
  const coh = coherence(m.vecs, content);
  let sense = 0.5;
  if (coh !== null) {
    const z = (coh - m.json.sense.mean) / m.json.sense.std;
    sense = Math.exp(-0.5 * z * z);
    s += 6 * sense;
  }
  // relevance: is the poem about the six words at all?
  if (field.vec) {
    const pv = centroid(m.vecs, content);
    if (pv) s += 4 * cos(pv, field.vec);
  }

  // do the new words suit the clauses they were put into?
  if (c.fit !== undefined) s += 8 * c.fit;

  // sound: alliteration, assonance, echoes at line ends, a rhythm that doesn't stumble
  const sound = soundScore(m, c.shown);
  s += 6 * sound;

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
  return { s, leg, sense, sound };
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
export type MusePoem = { lines: string[]; seed: number; legibility: number | null; sense: number | null; sound?: number | null };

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

export type Scored = { c: Candidate; s: number; leg: number; sense: number; sound: number };

/** Every candidate for these words, best first. */
export function rankCandidates(m: MuseModel, rawWords: string[], seed: number): Scored[] {
  const inputs = [...new Set(rawWords.map(normalizeInput).filter(Boolean))];
  if (!inputs.length) return [];
  const rand = mulberry32(seed);
  const proxyOf = assignProxies(m, inputs, rand);
  const field: Field = { vec: centroid(m.vecs, [...proxyOf.keys()]), sim: new Map() };

  const scored: Scored[] = [];
  for (let i = 0; i < CFG.candidates; i++) {
    const c = generateOne(m, proxyOf, rand, field);
    if (c) scored.push({ c, ...score(m, c, inputs, field) });
  }
  const near = new Map<string, string[]>();
  const neighbours = (tag: Tag, shape: string) => {
    const k = tag + ':' + shape;
    if (!near.has(k)) {
      const pool = m.byTagShape.get(k) ?? [];
      near.set(k, field.vec
        ? pool.map((w) => [w, cos(m.vecs.get(w)!, field.vec!)] as const).sort((a, b) => b[1] - a[1]).slice(0, 80).map(([w]) => w)
        : pool.slice(0, 80));
    }
    return near.get(k)!;
  };
  for (let i = 0; i < CFG.templates; i++) {
    const c = generateTemplate(m, inputs, rand, field, neighbours);
    if (c) scored.push({ c, ...score(m, c, inputs, field) });
  }
  scored.sort((a, b) => b.s - a.s);

  return scored;
}

export function compose(m: MuseModel, rawWords: string[], seed: number): MusePoem {
  if (![...rawWords].some((w) => normalizeInput(w))) {
    return { lines: ['give me words', 'and I will give you', 'something back'], seed, legibility: null, sense: null };
  }
  const scored = rankCandidates(m, rawWords, seed);
  const rand = mulberry32(seed ^ 0x9e3779b9);
  const top = scored.slice(0, 12);
  if (!top.length) return { lines: ['the machine', 'was quiet', 'try again'], seed, legibility: null, sense: null };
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
    sense: chosen.sense,
    sound: chosen.sound,
  };
}

// ---------------------------------------------------------------------------
// Judging lines written elsewhere (by the small language model)
// ---------------------------------------------------------------------------
/** Score finished lines by the same standards as the muse's own poems. */
export function scoreLines(m: MuseModel, rawWords: string[], lines: string[]): Scored {
  const inputs = [...new Set(rawWords.map(normalizeInput).filter(Boolean))];
  const toks = lines.map((l) => tokenize(l).flat());
  const stem = (w: string) => lemmaOf(m, w, 'N')?.lemma ?? lemmaOf(m, w, 'V')?.lemma ?? w;
  const flat = toks.flat().filter(isWord).map((w) => w.toLowerCase());
  const placed = new Set(inputs.filter((w) => {
    const sw = stem(w);
    return flat.some((t) => t === w || stem(t) === sw || (w.length > 4 && t.startsWith(w.slice(0, -1))));
  }));
  const field: Field = { vec: centroid(m.vecs, inputs), sim: new Map() };
  const c: Candidate = { model: toks, shown: toks, placed };
  return { c, ...score(m, c, inputs, field) };
}
