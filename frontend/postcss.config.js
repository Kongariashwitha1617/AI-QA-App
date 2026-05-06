/**
 * postcss.config.js — wires Tailwind into the CSS build pipeline.
 *
 * What: runs `tailwindcss` and `autoprefixer` when Vite compiles CSS.
 * Why: browsers sometimes need vendor prefixes; PostCSS adds them safely.
 */
export default {
  plugins: {
    tailwindcss: {},
    autoprefixer: {},
  },
};
