/**
 * Turn a public-domain Project Gutenberg text into the stochastic-muse corpus,
 * and keep its numbered fragments for the site's marginalia.
 *
 * Currently: Pascal, Pensées (W. F. Trotter translation, 1910), Gutenberg #18269.
 *
 *   npm run muse:gutenberg && npm run muse:books
 *
 * Reads  ../stochastic-muse/commonplace/raw/pensees-trotter.txt
 * Writes ../stochastic-muse/data/compiled/corpus.json   (input to muse:books)
 *        src/data/pensees.json                          (public domain; marginalia)
 */
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const museRepo = resolve(here, '../../stochastic-muse');
const src = resolve(museRepo, 'commonplace/raw/pensees-trotter.txt');
const corpusOut = resolve(museRepo, 'data/compiled/corpus.json');
const penseesOut = resolve(here, '../src/data/pensees.json');

const lines = readFileSync(src, 'utf8').split(/\r?\n/);
const start = lines.findIndex((l) => /^SECTION I$/.test(l.trim()));
// sections I–VIII: mind and style, the misery of man, the wager, diversion,
// morality, justice, philosophers. IX–XIV (perpetuity, prophecies, proofs,
// miracles, polemics) are left out: mostly scripture and argument.
const end = lines.findIndex((l, i) => i > start && l.trim() === 'SECTION IX');
const body = lines.slice(start, end);

// numbered pensées: a line holding only a number starts a new one
const pensees: { n: number; text: string }[] = [];
let cur: { n: number; paras: string[]; buf: string[] } | null = null;
const flush = () => {
  if (!cur) return;
  if (cur.buf.length) cur.paras.push(cur.buf.join(' '));
  const text = cur.paras
    .join('\n\n')
    .replace(/\[\d+\]/g, '')
    .replace(/\b(?!ill\b|mix\b|dim\b|mild\b|civil\b|vivid\b|lid\b)[ivxlcIVXLC]{2,}\b\.?/g, '')
    .replace(/_/g, '')
    .replace(/--/g, ' — ')
    .replace(/\s+([,.;:])/g, '$1')
    .replace(/[ \t]+/g, ' ')
    .trim();
  if (text) pensees.push({ n: cur.n, text });
};
for (const raw of body) {
  const l = raw.trim();
  if (/^\d+$/.test(l)) {
    flush();
    cur = { n: Number(l), paras: [], buf: [] };
    continue;
  }
  if (!cur || /^SECTION\b/.test(l) || (l === l.toUpperCase() && /[A-Z]/.test(l) && l.length < 80 && !cur.buf.length && !cur.paras.length)) continue;
  if (l === '') {
    if (cur.buf.length) cur.paras.push(cur.buf.join(' '));
    cur.buf = [];
  } else cur.buf.push(l);
}
flush();

const passages = pensees.flatMap((p) => p.text.split('\n\n')).map((text, i) => ({ text, paragraph_index: i }));
const corpus = {
  version: 'gutenberg-1',
  sources: {
    'pascal-pensees': {
      passages,
      total_tokens: passages.reduce((a, p) => a + p.text.split(/\s+/).length, 0),
      total_passages: passages.length,
      language: 'en',
      rights: 'public_domain',
      status: 'ok',
      include_in_generation: true,
      include_in_style_profile: true,
      include_in_phrase_blacklist: true,
    },
  },
};

mkdirSync(dirname(corpusOut), { recursive: true });
writeFileSync(corpusOut, JSON.stringify(corpus));

// short single-paragraph pensées are the ones that fit in a margin
const marginal = pensees
  .filter((p) => !p.text.includes('\n\n'))
  .map((p) => ({ n: p.n, text: p.text }))
  .filter((p) => {
    const w = p.text.split(/\s+/).length;
    return w >= 6 && w <= 60 && !/\b(Matt|Luke|Isa|Psalm|Gen|Deut|Exod|John)\b|\d+, \d+/.test(p.text);
  });
writeFileSync(penseesOut, JSON.stringify(marginal));

console.log(`${pensees.length} pensées → ${passages.length} passages (${corpus.sources['pascal-pensees'].total_tokens} words); ${marginal.length} short enough for margins`);
if (!existsSync(corpusOut)) process.exit(1);
