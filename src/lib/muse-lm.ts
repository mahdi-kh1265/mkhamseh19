/**
 * Browser side of the muse's language model, via transformers.js.
 * Nothing here runs (or downloads) until loadLM() is called.
 */
import { museLM } from '../data/muse-lm';

type LM = { tok: any; model: any };
let loading: Promise<LM> | null = null;

export const lmConfigured = () => !!museLM.id;

export function loadLM(onProgress?: (fraction: number) => void): Promise<LM> {
  if (loading) return loading;
  loading = (async () => {
    const t = await import('@huggingface/transformers');
    if (museLM.local) {
      t.env.allowRemoteModels = false;
      t.env.allowLocalModels = true;
      t.env.localModelPath = '/models/';
    }
    const bytes = new Map<string, [number, number]>();
    const progress_callback = (p: any) => {
      if (p.status !== 'progress' || !p.total) return;
      bytes.set(p.file, [p.loaded, p.total]);
      let a = 0, b = 0;
      for (const [x, y] of bytes.values()) { a += x; b += y; }
      onProgress?.(a / b);
    };
    const tok = await t.AutoTokenizer.from_pretrained(museLM.id);
    const model = await t.AutoModelForCausalLM.from_pretrained(museLM.id, { dtype: 'q8', device: 'wasm', progress_callback });
    return { tok, model };
  })();
  loading.catch(() => (loading = null));
  return loading;
}

const FUNCTION = new Set(['i', 'me', 'my', 'a', 'an', 'the', 'and', 'or', 'but', 'of', 'to', 'in', 'on', 'is', 'it', 'you', 'we', 'he', 'she', 'they']);

/** n drafts of three lines around the given words. */
export async function writeDrafts(words: string[], n = 4): Promise<string[][]> {
  const { tok, model } = await loadLM();
  const ws = words.map((w) => w.trim().toLowerCase().split(/\s+/)[0]?.replace(/[^a-zà-ÿ'-]/g, '') ?? '')
    .filter((w) => w && !FUNCTION.has(w));
  const prompt = 'words: ' + ws.join(', ') + '\n---\n';
  // n copies of the same prompt in one batch: n independent drafts
  const inputs = tok(Array(n).fill(prompt));
  const out = await model.generate({
    ...inputs,
    max_new_tokens: 56,
    do_sample: true,
    temperature: 0.85,
    top_p: 0.92,
    repetition_penalty: 1.15,
  });
  // keep the end-of-text marker: in a batch, drafts that finish early go on
  // producing filler after it until the longest one is done
  const eos: string = tok.eos_token ?? '<|endoftext|>';
  const texts: string[] = tok.batch_decode(out, { skip_special_tokens: false });
  return texts
    .map((t) => t.split('\n---\n').slice(1).join('\n'))
    .filter((t) => t.includes(eos)) // finished on its own, not cut off mid-word
    .map((t) => t.split(eos)[0])
    .map((t) => t.replace(/<\|[^|]*\|>/g, '').replace(/["“”()]/g, ''))
    .map((t) => t.split('\n').map((l) => l.trim().replace(/[\s,;:]+$/, '')).filter(Boolean).slice(0, 3))
    .filter((ls) => ls.length === 3 && ls.every((l) => l.split(/\s+/).length <= 16) && !/\d/.test(ls.join(' ')));
}
