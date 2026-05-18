import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { resolve } from 'path'

export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: {
      '@': resolve(__dirname, 'src')
    }
  },
  server: {
    port: 5173,
    host: '0.0.0.0',
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        ws: true,
        configure: (proxy) => {
          proxy.on('proxyReq', (proxyReq, req) => {
            if (req.url?.startsWith('/api/stream/upload')) {
              proxyReq.setHeader('Connection', 'keep-alive')
            }
          })
          proxy.on('error', (err, req, res) => {
            console.log('[Vite Proxy] 后端服务未启动，请求失败:', req.url)
          })
        }
      }
    }
  }
})
