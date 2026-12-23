/**
 * Compile the commonplace books into the muse's book statistics.
 *
 *   1. In ../stochastic-muse: put the PDFs in commonplace/raw/, then
 *        uv run python scripts/ingest.py --manifest commonplace/manifest.yaml --out data/compiled/corpus.json
 *   2. Here:
 *        npm run muse:books
 *   3. Commit src/data/muse/books.json.
 *
 * What gets written is statistics, not text: word pairings and triples that
 * recur in a book (count ≥ 2 / ≥ 3), part-of-speech patterns, and which part of
 * speech each word tends to be. Anything said only once — the distinctive
 * sentences — is dropped, so no passage can be rebuilt from the file.
 *
 * Usage: node --experimental-strip-types scripts/muse-books.ts [corpus.json] [manifest.yaml]
 */
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tokenize, emptyCounts, addSeq, mergeCounts, addCooc, mergeCooc, type NgramCounts, type Cooc } from '../src/lib/muse-core.ts';
import { tagSentence, LexiconBuilder } from '../src/lib/muse-tag.ts';

const here = dirname(fileURLToPath(import.meta.url));
const corpusPath = resolve(process.argv[2] ?? resolve(here, '../../stochastic-muse/data/compiled/corpus.json'));
const manifestPath = resolve(process.argv[3] ?? resolve(here, '../../stochastic-muse/commonplace/manifest.yaml'));
const outPath = resolve(here, '../src/data/muse/books.json');

// Tunables
const BOOK_MASS = 12000; // total pseudo-tokens all books together contribute
const MIN_BI = 2;
const MIN_TRI = 3;
const MIN_UNI = 2;
const MAX_UNI = 9000;
const MAX_BI = 50000;
const MAX_TRI = 30000;

if (!existsSync(corpusPath)) {
  console.error(`No corpus at ${corpusPath}. Run the stochastic-muse ingest first.`);
  process.exit(1);
}

// manifest: id → weight, title/author (tiny YAML subset, no dependency)
const weights = new Map<string, number>();
const names = new Map<string, string>();
if (existsSync(manifestPath)) {
  let id = '', title = '', author = '';
  for (const line of readFileSync(manifestPath, 'utf8').split(/\r?\n/)) {
    const m = line.match(/^\s*-?\s*(id|weight|title|author):\s*"?(.*?)"?\s*$/);
    if (!m) continue;
    if (m[1] === 'id') { id = m[2]; title = ''; author = ''; }
    if (m[1] === 'weight') weights.set(id, Number(m[2]) || 1);
    if (m[1] === 'title') title = m[2];
    if (m[1] === 'author') { author = m[2]; names.set(id, `${title} — ${author}`); }
  }
}

const corpus = JSON.parse(readFileSync(corpusPath, 'utf8'));
const words = emptyCounts();
const tags = emptyCounts();
const lex = new LexiconBuilder();
const cooc: Cooc = {};
const used: string[] = [];

const entries = Object.entries<any>(corpus.sources ?? {}).filter(
  ([, s]) =>
    s.include_in_generation !== false &&
    (s.language ?? 'en') === 'en' &&
    !['excluded', 'non_english_excluded'].includes(s.status) &&
    (s.passages?.length ?? 0) > 0,
);
const wsum = entries.reduce((a, [id]) => a + (weights.get(id) ?? 1), 0);

for (const [id, src] of entries) {
  const raw = emptyCounts();
  const rawTags = emptyCounts();
  const srcLex = new LexiconBuilder();
  const srcCooc: Cooc = {};
  const free = src.rights === 'public_domain' || src.rights === 'owned';
  let tokens = 0;
  for (const p of src.passages) {
    for (const sent of tokenize(p.text ?? '')) {
      if (sent.length < 3) continue;
      addSeq(raw, sent);
      const t = tagSentence(sent);
      addSeq(rawTags, t);
      srcLex.add(sent, t);
      addCooc(srcCooc, sent);
      tokens += sent.length + 1;
    }
  }
  // prune what is said only once (not needed for public-domain text)
  if (!free) for (const [w, row] of Object.entries(srcCooc)) {
    for (const [c, n] of Object.entries(row)) if (n < 2) delete row[c];
  }
  if (!free) for (const [w, n] of Object.entries(raw.uni)) if (n < MIN_UNI) delete raw.uni[w];
  if (!free) for (const [k, row] of Object.entries(raw.bi)) {
    for (const [w, n] of Object.entries(row)) if (n < MIN_BI) delete row[w];
    if (!Object.keys(row).length) delete raw.bi[k];
  }
  if (!free) for (const [k, row] of Object.entries(raw.tri)) {
    for (const [w, n] of Object.entries(row)) if (n < MIN_TRI) delete row[w];
    if (!Object.keys(row).length) delete raw.tri[k];
  }
  const scale = (BOOK_MASS * (weights.get(id) ?? 1)) / wsum / Math.max(tokens, 1);
  mergeCounts(words, raw, scale);
  mergeCounts(tags, rawTags, scale);
  lex.merge(srcLex.votesJSON(), scale);
  mergeCooc(cooc, srcCooc); // meaning keeps full counts: PPMI is about who keeps company, not how loud
  used.push(names.get(id) ?? id);
  console.log(`${id}: ${tokens} tokens`);
}

// cap sizes so the browser download stays reasonable
function topEntries(r: Record<string, number>, k: number) {
  return Object.fromEntries(Object.entries(r).sort((a, b) => b[1] - a[1]).slice(0, k));
}
const keep = new Set(Object.keys(topEntries(words.uni, MAX_UNI)));
keep.add('<s>');
keep.add('</s>');
function capRows(r: NgramCounts['bi'], k: number, filter = true) {
  const flat: [string, string, number][] = [];
  for (const [c, row] of Object.entries(r)) {
    if (filter && !c.split(' ').every((x) => keep.has(x))) continue;
    for (const [w, n] of Object.entries(row)) if (!filter || keep.has(w)) flat.push([c, w, n]);
  }
  flat.sort((a, b) => b[2] - a[2]);
  const out: NgramCounts['bi'] = {};
  for (const [c, w, n] of flat.slice(0, k)) (out[c] ??= {})[w] = Math.round(n * 1000) / 1000;
  return out;
}
const round = (r: Record<string, number>) =>
  Object.fromEntries(Object.entries(r).map(([k, v]) => [k, Math.round(v * 1000) / 1000]));

const lexVotes = Object.fromEntries(
  Object.entries(lex.votesJSON())
    .filter(([w]) => keep.has(w))
    .map(([w, row]) => [w, round(row)]),
);

const out = {
  sources: used,
  words: {
    uni: round(Object.fromEntries([...keep].filter((w) => words.uni[w]).map((w) => [w, words.uni[w]]))),
    bi: capRows(words.bi, MAX_BI),
    tri: capRows(words.tri, MAX_TRI),
  },
  tags: { uni: round(tags.uni), bi: capRows(tags.bi, 1e9, false), tri: capRows(tags.tri, 1e9, false) },
  lexicon: lexVotes,
  cooc: Object.fromEntries(
    Object.entries(cooc)
      .filter(([w]) => keep.has(w))
      .map(([w, row]) => [w, round(Object.fromEntries(Object.entries(row).filter(([c]) => keep.has(c))))]),
  ),
};

mkdirSync(dirname(outPath), { recursive: true });
writeFileSync(outPath, JSON.stringify(out));
console.log(`wrote ${outPath} (${(JSON.stringify(out).length / 1024).toFixed(0)} KB) from ${used.length} sources`);
