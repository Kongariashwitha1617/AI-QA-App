/**
 * tailwind.config.js — configures Tailwind CSS scanning paths.
 *
 * What: lists files where class names like `flex` and `bg-slate-900` appear.
 * Why: Tailwind removes unused CSS, but only if it can see your JSX files.
 */
/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {},
  },
  plugins: [],
};
