import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";

const api = "http://localhost:8000";

export default defineConfig({
  plugins: [vue()],
  // Сборка попадает в пакет chemlit, и её раздаёт FastAPI вместе с API
  build: { outDir: "../src/chemlit/static", emptyOutDir: true },
  // npm run dev: интерфейс на :5173, запросы к API проксируются на :8000
  server: {
    proxy: Object.fromEntries(
      ["/health", "/search", "/ask", "/feedback", "/documents", "/stats", "/metrics", "/docs", "/openapi.json"]
        .map((path) => [path, api]),
    ),
  },
});
