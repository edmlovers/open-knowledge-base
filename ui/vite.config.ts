import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// In development the UI runs on Vite and proxies API calls to the Rust server.
const api = process.env.OKB_API_URL ?? 'http://127.0.0.1:8080'

export default defineConfig({
  plugins: [vue()],
  server: {
    proxy: {
      '/v1': api,
      '/healthz': api,
    },
  },
})
