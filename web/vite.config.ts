import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  build: { rollupOptions: { input: ["index.html", "staff/index.html", "results/index.html"] } },
  server: { proxy: { "/api": { target: "http://127.0.0.1:8000", ws: true } } },
});
