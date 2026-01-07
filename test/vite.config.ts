import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { resolve } from 'path'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    host: true,
    strictPort: true
  },
  resolve: {
    alias: {
      '@': resolve(__dirname, './src'),
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: true,
    rollupOptions: {
      input: {
        main: resolve(__dirname, 'index.html'),
        'pcm16-processor': resolve(__dirname, 'src/audio/worklets/pcm16-processor.js'),
        'enhanced-pcm16-processor': resolve(__dirname, 'src/audio/worklets/enhanced-pcm16-processor.js')
      },
      output: {
        manualChunks: {
          vendor: ['react', 'react-dom'],
        },
      },
    },
  },
  define: {
    // Make environment variables available to the client
    'process.env': process.env,
  },
})
