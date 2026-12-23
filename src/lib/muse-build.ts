/**
 * Build-time assembly of the muse's model (runs during `astro build`).
 * Fragments are always fresh; book statistics come from src/data/muse/books.json
 * (see scripts/muse-books.ts) when it exists.
 */
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fragments } from '../data/fragments.ts';
import {
  COPY_WINDOW, STOP, TAG_PARAMS, Ngram, addCooc, addSeq, centroid, coherence, emptyCounts, isContent, isWord,
  legibilityFeatures, mergeCooc, mergeCounts, mulberry32, tokenize, unpackVectors,
  type Cooc, type Legibility, type MuseModelJSON, type NgramCounts, type Skeleton, type Tag,
} from './muse-core.ts';
import { buildVectors } from './muse-vectors.ts';
import pensees from '../data/pensees.json' with { type: 'json' };
import { LexiconBuilder, tagSentence } from './muse-tag.ts';

const FRAG_WEIGHT = 6; // your own voice counts this many times over
const PARAMS = { a2: 1.6, a1: 2.2, b: 0.5 };

type Books = {
  sources: string[];
  words: NgramCounts;
  tags: NgramCounts;
  lexicon: Record<string, Record<string, number>>;
  cooc?: Cooc;
};

function loadBooks(): Books | null {
  const p = resolve(process.cwd(), 'src/data/muse/books.json');
  return existsSync(p) ? JSON.parse(readFileSync(p, 'utf8')) : null;
}

type Tagged = { toks: string[]; tags: Tag[] };

function assemble(sents: Tagged[], books: Books | null) {
  const words = emptyCounts();
  const tags = emptyCounts();
  const lex = new LexiconBuilder();
  for (const s of sents) {
    addSeq(words, s.toks, FRAG_WEIGHT);
    addSeq(tags, s.tags, FRAG_WEIGHT);
    lex.add(s.toks, s.tags, FRAG_WEIGHT);
  }
  if (books) {
    mergeCounts(words, books.words);
    mergeCounts(tags, books.tags);
    lex.merge(books.lexicon);
  }
  return { words, tags, lexicon: lex.resolve() };
}

// --- calibration: real lines vs. scrambled ones -----------------------------
function toLines(toks: string[]): string[][] {
  const n = toks.length;
  const a = Math.round(n / 3), b = Math.round((2 * n) / 3);
  return [toks.slice(0, a), toks.slice(a, b), toks.slice(b)].filter((l) => l.length);
}

function fitLogistic(X: number[][], y: number[]): Legibility {
  const d = X[0].length;
  const mean = Array(d).fill(0), std = Array(d).fill(0);
  for (const x of X) x.forEach((v, i) => (mean[i] += v / X.length));
  for (const x of X) x.forEach((v, i) => (std[i] += (v - mean[i]) ** 2 / X.length));
  for (let i = 0; i < d; i++) std[i] = Math.sqrt(std[i]) || 1;
  const Z = X.map((x) => x.map((v, i) => (v - mean[i]) / std[i]));
  const w = Array(d).fill(0);
  let b = 0;
  const lr = 0.1, l2 = 0.01;
  for (let it = 0; it < 3000; it++) {
    const gw = Array(d).fill(0);
    let gb = 0;
    Z.forEach((z, k) => {
      const p = 1 / (1 + Math.exp(-(b + z.reduce((s, v, i) => s + v * w[i], 0))));
      const e = p - y[k];
      z.forEach((v, i) => (gw[i] += (e * v) / Z.length));
      gb += e / Z.length;
    });
    for (let i = 0; i < d; i++) w[i] -= lr * (gw[i] + l2 * w[i]);
    b -= lr * gb;
  }
  return { mean, std, w, b };
}

function calibrate(sents: Tagged[], books: Books | null) {
  const rand = mulberry32(19);
  const held: Tagged[] = [], train: Tagged[] = [];
  for (const s of sents) (rand() < 0.25 ? held : train).push(s);
  const m = assemble(train, books);
  const W = new Ngram(m.words, PARAMS.a2, PARAMS.a1, PARAMS.b);
  const T = new Ngram(m.tags, TAG_PARAMS.a2, TAG_PARAMS.a1, TAG_PARAMS.b);
  const tagOf = (w: string) => m.lexicon[w] ?? 'N';

  // windows of 7–16 tokens from held-out sentences
  const pos: string[][] = [];
  for (const s of held) {
    const t = s.toks;
    if (t.length < 7) continue;
    for (let i = 0; i + 7 <= t.length; i += 4) pos.push(t.slice(i, i + Math.min(16, 7 + Math.floor(rand() * 9))));
  }
  const vocab = Object.keys(m.words.uni).filter(isWord);
  const shuffle = (a: string[]) => {
    const r = [...a];
    for (let i = r.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [r[i], r[j]] = [r[j], r[i]];
    }
    return r;
  };
  const X: number[][] = [], y: number[] = [];
  for (const p of pos) {
    X.push(legibilityFeatures(W, T, toLines(p), tagOf)); y.push(1);
    X.push(legibilityFeatures(W, T, toLines(shuffle(p)), tagOf)); y.push(0);
    const salad = p.map(() => vocab[Math.floor(rand() * vocab.length)]);
    X.push(legibilityFeatures(W, T, toLines(salad), tagOf)); y.push(0);
  }
  const L = fitLogistic(X, y);

  // how well does it separate? (printed during build)
  let correct = 0;
  X.forEach((x, i) => {
    let z = L.b;
    x.forEach((v, j) => (z += L.w[j] * ((v - L.mean[j]) / L.std[j])));
    if ((z > 0 ? 1 : 0) === y[i]) correct++;
  });
  console.log(`[muse] legibility calibrated on ${X.length} lines, ${(100 * correct / X.length).toFixed(0)}% separated`);
  return L;
}

// --- skeletons: real clauses to borrow grammar from ---------------------------
const SLOT = new Set<Tag>(['N', 'V', 'ADJ', 'ADV']);
const ENDS = new Set<Tag>(['N', 'V', 'ADJ', 'ADV', 'PRO']);

function clauses(s: Tagged): Skeleton[] {
  const out: Skeleton[] = [];
  let t: string[] = [], g: Tag[] = [];
  const flush = () => {
    const words = t.filter(isWord).length;
    const slots = g.filter((x, i) => SLOT.has(x) && !STOP.has(t[i].toLowerCase())).length;
    if (words >= 2 && words <= 10 && slots >= 1 && ENDS.has(g[g.length - 1]) && !STOP.has(t[t.length - 1].toLowerCase())) {
      out.push({ t, g, f: 1 });
    }
    t = []; g = [];
  };
  s.toks.forEach((tok, i) => {
    if (s.tags[i] === ',' || tok === '?') { flush(); return; }
    t.push(tok); g.push(s.tags[i]);
  });
  flush();
  return out;
}

let cached: MuseModelJSON | null = null;

export function buildMuseModel(): MuseModelJSON {
  if (cached) return cached;
  const books = loadBooks();

  const sents: Tagged[] = [];
  for (const f of fragments) {
    for (const toks of tokenize(f.body ?? '')) sents.push({ toks, tags: tagSentence(toks) });
  }
  const m = assemble(sents, books);

  const copy = new Set<string>();
  for (const s of sents) {
    const w = s.toks.filter(isWord).map((x) => x.toLowerCase());
    for (let i = 0; i + COPY_WINDOW <= w.length; i++) copy.add(w.slice(i, i + COPY_WINDOW).join(' '));
  }

  const CONTENT_TAGS = new Set(['N', 'V', 'ADJ', 'ADV']);
  const content = Object.entries(m.words.uni)
    .filter(([w, n]) => isWord(w) && n >= 2 && w.length > 2 && !STOP.has(w.toLowerCase()) && CONTENT_TAGS.has(m.lexicon[w]))
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4000)
    .map(([w]) => w);

  // meaning: word vectors from who-keeps-company-with-whom
  const cooc: Cooc = {};
  for (const s of sents) addCooc(cooc, s.toks, FRAG_WEIGHT);
  if (books?.cooc) mergeCooc(cooc, books.cooc);
  const vectors = buildVectors(cooc);
  const vecs = unpackVectors(vectors);

  // what "making sense" looks like in your own lines: how tightly their
  // content words hang together. Poems are later pulled toward this band —
  // not toward maximum closeness, which would be cliché.
  const cs: number[] = [];
  for (const s of sents) {
    const t = s.toks;
    for (let i = 0; i + 7 <= t.length; i += 4) {
      const c = coherence(vecs, t.slice(i, i + 14).filter(isContent));
      if (c !== null) cs.push(c);
    }
  }
  const mean = cs.reduce((a, b) => a + b, 0) / Math.max(cs.length, 1);
  const std = Math.sqrt(cs.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(cs.length, 1)) || 0.1;
  console.log(`[muse] ${vectors.words.length} word vectors; sense band ${mean.toFixed(3)} ± ${std.toFixed(3)}`);

  const skeletons: Skeleton[] = sents.flatMap(clauses);
  for (const p of pensees as { text: string }[]) {
    for (const toks of tokenize(p.text)) {
      for (const c of clauses({ toks, tags: tagSentence(toks) })) skeletons.push({ ...c, f: 0 });
    }
  }
  console.log(`[muse] ${skeletons.length} skeleton clauses`);

  cached = {
    skeletons,
    vectors,
    sense: { mean, std },
    words: m.words,
    tags: m.tags,
    lexicon: m.lexicon,
    content,
    copyGrams: [...copy],
    legibility: calibrate(sents, books),
    params: PARAMS,
    sources: ['fragments', ...(books?.sources ?? [])],
  };
  return cached;
}

/** Build-time: a meaning vector for any text (used for marginalia). */
export function textVector(text: string) {
  const vecs = unpackVectors(buildMuseModel().vectors);
  return centroid(vecs, tokenize(text).flat().filter(isContent));
}

export function museVectors() {
  return unpackVectors(buildMuseModel().vectors);
}
