import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, strictPort: true }, // the API only accepts this address
  test: { environment: 'jsdom', restoreMocks: true },
})
