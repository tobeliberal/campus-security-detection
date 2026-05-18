<template>
  <div class="min-h-screen bg-dark-900">
    <header class="bg-dark-800 border-b border-dark-600 px-6 py-4">
      <div class="flex items-center justify-between">
        <div class="flex items-center gap-4">
          <div class="flex items-center gap-3">
            <div class="w-10 h-10 bg-primary-500 rounded-lg flex items-center justify-center">
              <svg class="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z" />
              </svg>
            </div>
            <div>
              <h1 class="text-xl font-bold text-white">校园安防监控系统</h1>
              <p class="text-xs text-gray-400">目标检测与越界预警系统 v1.0</p>
            </div>
          </div>
        </div>
        
        <nav class="flex items-center gap-4">
          <router-link to="/" class="text-sm text-gray-400 hover:text-white transition-colors flex items-center gap-1">
            <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M3 12l2-2m0 0l7-7 7 7M5 10v10a1 1 0 001 1h3m10-11l2 2m-2-2v10a1 1 0 01-1 1h-3m-6 0a1 1 0 001-1v-4a1 1 0 011-1h2a1 1 0 011 1v4a1 1 0 001 1m-6 0h6" />
            </svg>
            实时监控
          </router-link>
          <router-link to="/config" class="text-sm text-gray-400 hover:text-white transition-colors flex items-center gap-1">
            <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M11 5H6a2 2 0 00-2 2v11a2 2 0 002 2h11a2 2 0 002-2v-5m-1.414-9.414a2 2 0 112.828 2.828L11.828 15H9v-2.828l8.586-8.586z" />
            </svg>
            区域配置
          </router-link>
          <router-link to="/alerts" class="text-sm text-gray-400 hover:text-white transition-colors flex items-center gap-1">
            <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 17h5l-1.405-1.405A2.032 2.032 0 0118 14.158V11a6.002 6.002 0 00-4-5.659V5a2 2 0 10-4 0v.341C7.67 6.165 6 8.388 6 11v3.159c0 .538-.214 1.055-.595 1.436L4 17h5m6 0v1a3 3 0 11-6 0v-1m6 0H9" />
            </svg>
            告警记录
          </router-link>
        </nav>
        
        <div class="flex items-center gap-6">
          <div class="flex items-center gap-2">
            <span class="status-dot" :class="store.streamStatus.is_running ? 'online' : 'offline'"></span>
            <span class="text-sm text-gray-400">
              {{ store.streamStatus.is_running ? (store.streamStatus.source_type === 'video' ? '视频分析中' : '监控运行中') : '监控已停止' }}
            </span>
          </div>
          
          <div class="text-sm text-gray-400">
            {{ currentTime }}
          </div>
        </div>
      </div>
    </header>

    <main class="p-4">
      <router-view />
    </main>
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import { useSecurityStore } from '@/stores/security'

const store = useSecurityStore()

const currentTime = ref('')

const updateTime = () => {
  const now = new Date()
  currentTime.value = now.toLocaleString('zh-CN', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit'
  })
}

let _timeTimer = null

onMounted(async () => {
  updateTime()
  _timeTimer = setInterval(updateTime, 1000)
  const ready = await store.waitForBackend(15)
  if (ready) {
    store.fetchZones()
    store.fetchIoTStatus()
  }
})

onUnmounted(() => {
  if (_timeTimer) clearInterval(_timeTimer)
})
</script>
