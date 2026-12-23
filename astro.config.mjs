// @ts-check
import { defineConfig } from 'astro/config';
import sitemap from '@astrojs/sitemap';

// https://astro.build/config
export default defineConfig({
  site: 'https://mkhamseh19.com',
  integrations: [sitemap({ filter: (page) => !/\/(3am|muse-model\.json)\/?$/.test(page) })]
});
