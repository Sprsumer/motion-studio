/** Base-aware URLs for static robot assets.
 *
 * Local dev and root-domain hosts use "/data"; GitHub Pages project sites use
 * "/motion-studio/data" via Vite's BASE_URL.
 */
const base = import.meta.env.BASE_URL.endsWith('/')
  ? import.meta.env.BASE_URL
  : `${import.meta.env.BASE_URL}/`;

export const DATA_BASE = `${base}data`;
