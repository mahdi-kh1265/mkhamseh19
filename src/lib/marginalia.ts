/**
 * Marginalia: for each fragment, find the sentences that sit closest in
 * meaning to one of Pascal's short pensées (public domain, Trotter 1910),
 * and set that pensée in the margin beside them. Computed at build time
 * with the muse's word vectors; nothing is hand-picked.
 */
import { fragments } from '../data/fragments.ts';
import pensees from '../data/pensees.json' with { type: 'json' };
import { centroid, cos, isContent, tokenize } from './muse-core.ts';
import { museVectors } from './muse-build.ts';

export type Note = { after: number; n: number; text: string; score: number };
export type Annotated = { segments: string[]; notes: Note[]; title: Note | null };

const MIN_SCORE = 0.6; // below this the echo is too faint to be worth a margin

/** Splits fragment HTML at sentence ends; joining the pieces gives back the original exactly. */
export function segment(html: string): string[] {
  const parts = html.split(/(?<=[.!?”)])(\s+)(?=[A-Za-z“(])/);
  const out: string[] = [];
  for (let i = 0; i < parts.length; i += 2) out.push(parts[i] + (parts[i + 1] ?? ''));
  return out;
}

/** The fragment body with each annotated sentence quietly wrapped (no visible mark). */
export function annotate(a: Annotated): string {
  return a.segments
    .map((s, i) => {
      const k = a.notes.findIndex((n) => n.after === i);
      if (k < 0) return s;
      const body = s.trimEnd();
      return `<span class="echo" data-mg="${k}">${body}</span>${s.slice(body.length)}`;
    })
    .join('');
}

let cache: Map<string, Annotated> | null = null;

export function marginalia(): Map<string, Annotated> {
  if (cache) return cache;
  const vecs = museVectors();
  const words = (t: string) => tokenize(t.replace(/<[^>]+>/g, ' ')).flat().filter(isContent);
  const pv = (pensees as { n: number; text: string }[])
    .map((p) => ({ ...p, v: centroid(vecs, words(p.text)) }))
    .filter((p) => p.v && words(p.text).length >= 3);

  const used = new Set<number>();
  cache = new Map();
  for (const f of fragments) {
    const segments = segment(f.body ?? '');
    const total = words(f.body ?? '').length;
    const want = total > 120 ? 2 : 1;
    const pairs: Note[] = [];
    segments.forEach((s, i) => {
      if (words(s).length < 4) return;
      const sv = centroid(vecs, words(s));
      if (!sv) return;
      for (const p of pv) pairs.push({ after: i, n: p.n, text: p.text, score: cos(sv, p.v!) });
    });
    pairs.sort((a, b) => b.score - a.score);
    const notes: Note[] = [];
    for (const p of pairs) {
      if (notes.length >= want || p.score < MIN_SCORE) break;
      if (used.has(p.n) || notes.some((x) => x.after === p.after)) continue;
      notes.push(p);
      used.add(p.n);
    }
    notes.sort((a, b) => a.after - b.after);

    // the title carries the pensée closest to the fragment as a whole
    let title: Note | null = null;
    const fv = centroid(vecs, words(f.body ?? ''));
    if (fv) {
      for (const p of pv) {
        if (used.has(p.n)) continue;
        const score = cos(fv, p.v!);
        if (!title || score > title.score) title = { after: -1, n: p.n, text: p.text, score };
      }
      if (title) used.add(title.n);
    }
    cache.set(f.slug, { segments, notes, title });
  }
  return cache;
}
