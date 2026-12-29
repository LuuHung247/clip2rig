import { fileURLToPath, URL } from 'node:url';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

const api = {
  target: process.env.CLIP2RIG_API_URL ?? 'http://127.0.0.1:7840',
  changeOrigin: false,
};

// No other site may show this page in a frame. The API says the same of its own pages.
const headers = { 'Content-Security-Policy': "frame-ancestors 'none'", 'X-Content-Type-Options': 'nosniff' };

export default defineConfig({
  plugins: [react()],
  // Browsers that cannot preload a module only fetch it a little later.
  build: { modulePreload: false },
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    // Vite lets every localhost page read the API by default.
    cors: false,
    headers,
    proxy: {
      '/api': api,
      // Pages the server makes itself, for an AI or anybody without JavaScript.
      '/outputs': api,
    },
  },
  preview: { host: '127.0.0.1', port: 4173, strictPort: true, headers },
});
