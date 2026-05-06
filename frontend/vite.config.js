/**
 * vite.config.js — tells Vite how to build this React app.
 *
 * What: enables the React plugin and exposes `import.meta.env.VITE_API_URL` at build time.
 * Why: Vite is fast and is the assignment-required alternative to create-react-app.
 */
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    host: true,
  },
});
