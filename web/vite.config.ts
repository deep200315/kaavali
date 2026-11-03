import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const api = { "/api": { target: "http://127.0.0.1:8004" } };

export default defineConfig({
  plugins: [react()],
  server: { port: 5174, strictPort: true, proxy: api },
  preview: { port: 5174, strictPort: true, proxy: api },
});
