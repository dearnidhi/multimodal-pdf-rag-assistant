import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      // Proxy API calls to the FastAPI backend during local dev, so the
      // frontend can call relative paths (e.g. fetch('/status')) with no
      // CORS/base-URL wiring in the client code.
      '/status': 'http://localhost:8000',
      '/faq': 'http://localhost:8000',
      '/process_pdf': 'http://localhost:8000',
      '/process_progress': 'http://localhost:8000',
      '/chat': 'http://localhost:8000',
      '/reset_chat': 'http://localhost:8000',
      // Images referenced in chat answers are served from this endpoint
      // (short URL) instead of being embedded inline as base64.
      '/image': 'http://localhost:8000',
    },
  },
})
