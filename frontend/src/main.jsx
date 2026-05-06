/**
 * main.jsx — mounts the React app into the HTML page.
 *
 * What: renders `<App />` into the `#root` div and imports Tailwind styles.
 * Why: every Vite + React app needs a small entry file like this.
 */
import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App.jsx";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
