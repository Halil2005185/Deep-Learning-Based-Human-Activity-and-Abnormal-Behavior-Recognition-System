import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// base './' so the built site (dist/) also works from a sub-folder.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  base: './',
})
