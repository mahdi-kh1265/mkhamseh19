/**
 * Build-time part-of-speech tagging for the muse (compromise.js).
 * Never shipped to the browser: the browser gets a word → tag lexicon.
 */
import nlp from 'compromise';
import { STOP, isWord, tagOfPunct, type Tag } from './muse-core.ts';

const ORDER: [string, Tag][] = [
  ['Pronoun', 'PRO'],
  ['Determiner', 'D'],
  ['Preposition', 'P'],
  ['Conjunction', 'C'],
  ['Verb', 'V'],
  ['Adjective', 'ADJ'],
  ['Adverb', 'ADV'],
  ['Value', 'NUM'],
  ['Noun', 'N'],
];

function coarse(tags: string[]): Tag {
  for (const [name, t] of ORDER) if (tags.includes(name)) return t;
  return 'X';
}

/** Tags one tokenized sentence; returns a tag per token. */
export function tagSentence(tokens: string[]): Tag[] {
  const words = tokens.filter(isWord);
  const terms: { text: string; tags: string[] }[] = [];
  const json = nlp(words.join(' ')).json({ terms: { tags: true, normal: true } }) as any[];
  for (const s of json) for (const t of s.terms) terms.push({ text: (t.normal ?? t.text ?? '').toLowerCase(), tags: t.tags ?? [] });

  const out: Tag[] = [];
  let j = 0;
  for (const tok of tokens) {
    const p = tagOfPunct(tok);
    if (p) { out.push(p); continue; }
    const lw = tok.toLowerCase();
    let tag: Tag = 'X';
    // compromise may split contractions; scan a little ahead to re-align
    for (let k = j; k < Math.min(j + 3, terms.length); k++) {
      const tt = terms[k].text.replace(/[^a-zà-ÿ'-]/g, '');
      if (tt && (tt === lw || lw.startsWith(tt) || tt.startsWith(lw))) {
        tag = coarse(terms[k].tags);
        j = k + 1;
        break;
      }
    }
    out.push(tag);
  }
  return out;
}

/** Accumulates per-word tag votes; resolves to each word's most common tag. */
export class LexiconBuilder {
  votes = new Map<string, Map<Tag, number>>();
  add(tokens: string[], tags: Tag[], weight = 1) {
    tokens.forEach((w, i) => {
      if (!isWord(w)) return;
      let m = this.votes.get(w);
      if (!m) this.votes.set(w, (m = new Map()));
      m.set(tags[i], (m.get(tags[i]) ?? 0) + weight);
    });
  }
  merge(lex: Record<string, Record<string, number>>, weight = 1) {
    for (const [w, row] of Object.entries(lex)) {
      let m = this.votes.get(w);
      if (!m) this.votes.set(w, (m = new Map()));
      for (const [t, n] of Object.entries(row)) m.set(t as Tag, (m.get(t as Tag) ?? 0) + n * weight);
    }
  }
  votesJSON(): Record<string, Record<string, number>> {
    const o: Record<string, Record<string, number>> = {};
    for (const [w, m] of this.votes) o[w] = Object.fromEntries(m);
    return o;
  }
  resolve(): Record<string, Tag> {
    const o: Record<string, Tag> = {};
    for (const [w, m] of this.votes) {
      let best: Tag = 'X', bn = -1;
      for (const [t, n] of m) if (n > bn) { best = t; bn = n; }
      o[w] = best;
    }
    return o;
  }
}

/**
 * Inflection table: word → "lemma|FORM", lemma → its forms.
 * Verbs: VB VBZ VBD VBG VBN. Nouns: NN NNS.
 * Lets the browser turn "becoming" into "become" when a clause needs a base verb.
 */
export const VFORMS = ['VB', 'VBZ', 'VBD', 'VBG', 'VBN'] as const;
export function inflections(words: Iterable<string>, lexicon: Record<string, Tag>) {
  const infl: Record<string, string> = {};
  const forms: Record<string, string[]> = {};
  const ok = (f: unknown): f is string => typeof f === 'string' && /^[a-z]+$/.test(f);
  for (const w0 of words) {
    const w = w0.toLowerCase();
    if (infl[w] || !/^[a-z]{3,}$/.test(w) || STOP.has(w)) continue;
    const t = lexicon[w0] ?? lexicon[w];
    if (t === 'V') {
      let v = nlp(w).verbs();
      if (!v.found) v = nlp(w).tag('Verb').verbs();
      const c = (v.conjugate() as any[])[0];
      if (!c) continue;
      const f = [c.Infinitive, c.PresentTense, c.PastTense, c.Gerund, c.Participle ?? c.PastTense];
      if (!f.every(ok)) continue;
      const i = f.indexOf(w);
      if (i < 0) continue;
      forms['v:' + f[0]] = f;
      infl[w] = f[0] + '|' + VFORMS[i];
    } else if (t === 'N') {
      let n = nlp(w).nouns();
      if (!n.found) n = nlp(w).tag('Noun').nouns();
      if (!n.found) continue;
      const plural = n.isPlural().found;
      const sing = plural ? nlp(w).tag('Noun').nouns().toSingular().text() : w;
      const pl = plural ? w : nlp(w).tag('Noun').nouns().toPlural().text();
      if (!ok(sing) || !ok(pl) || sing === pl) continue;
      forms['n:' + sing] = [sing, pl];
      infl[w] = sing + '|' + (plural ? 'NNS' : 'NN');
    }
  }
  return { infl, forms };
}
