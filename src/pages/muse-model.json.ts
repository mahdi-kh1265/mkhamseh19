// The muse's compiled model, written to /muse-model.json at build time.
import { buildMuseModel } from '../lib/muse-build.ts';

export function GET() {
  return new Response(JSON.stringify(buildMuseModel()), {
    headers: { 'Content-Type': 'application/json' },
  });
}
