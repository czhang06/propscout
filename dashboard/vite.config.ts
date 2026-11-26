import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base "./" so the built site works from any folder or static host.
export default defineConfig({ plugins: [react()], base: "./", server: { port: 5173 } });
