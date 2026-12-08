import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 6001,
    proxy: {
      "/auth": "http://localhost:6000",
      "/cameras": "http://localhost:6000",
      "/persons": "http://localhost:6000",
      "/attendance": "http://localhost:6000",
      "/ws": {
        target: "ws://localhost:6000",
        ws: true,
      },
    },
  },
});
