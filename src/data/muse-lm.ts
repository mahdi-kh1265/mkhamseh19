/**
 * The muse's small language model (SmolLM2-135M, fine-tuned on the fragments
 * and Pascal; see stochastic-muse/lm). Loaded only when someone uses the muse.
 *
 * id:    the Hugging Face model repo it's served from ('' = off, the muse
 *        uses only its own statistics)
 * local: serve from /public/models/<id> instead (for testing on this machine)
 */
export const museLM = {
  id: 'mahdikh1265/muse-lm',
  local: false,
};
