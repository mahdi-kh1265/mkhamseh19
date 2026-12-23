/**
 * The night log — only ever shown on the 3am page.
 * Add an entry whenever you're up at that hour. Newest first.
 *
 *   { date: '2027-01-04', time: '3:12', text: 'the laser locked on the third try.' },
 */
export type NightEntry = { date: string; time: string; text: string };

export const nightLog: NightEntry[] = [];

/**
 * The 3am photo: drop a file at public/images/3am.jpg and it appears.
 * Until then the frame stays dark.
 */
export const nightPhoto = { src: '/images/3am.jpg', caption: 'the lab, 3 am' };
