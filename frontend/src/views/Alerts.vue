<template>
  <div class="h-[calc(100vh-120px)]">
    <div class="card h-full">
      <div class="card-header">
        <div class="card-title">
          <svg class="w-5 h-5 text-danger" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2" />
          </svg>
          告警记录
        </div>
        
        <div class="flex items-center gap-2">
          <button 
            @click="refreshAlerts"
            class="btn btn-secondary text-sm"
          >
            刷新
          </button>
          <button 
            @click="clearAllAlerts"
            class="btn btn-danger text-sm"
          >
            清除全部
          </button>
        </div>
      </div>
      
      <div class="grid grid-cols-3 gap-4 mb-6">
        <div class="stat-card">
          <div class="stat-icon bg-danger/20 text-danger">
            <svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
            </svg>
          </div>
          <div class="stat-content">
            <div class="stat-value">{{ store.alertStatistics.total }}</div>
            <div class="stat-label">总告警数</div>
          </div>
        </div>
        
        <div class="stat-card">
          <div class="stat-icon bg-warning/20 text-warning">
            <svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
          </div>
          <div class="stat-content">
            <div class="stat-value">{{ store.alertStatistics.by_level?.warning || 0 }}</div>
            <div class="stat-label">警告级别</div>
          </div>
        </div>
        
        <div class="stat-card">
          <div class="stat-icon bg-danger/20 text-danger">
            <svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M20.618 5.984A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
            </svg>
          </div>
          <div class="stat-content">
            <div class="stat-value">{{ store.alertStatistics.by_level?.critical || 0 }}</div>
            <div class="stat-label">严重级别</div>
          </div>
        </div>
      </div>
      
      <div class="overflow-x-auto">
        <table class="w-full">
          <thead>
            <tr class="border-b border-dark-600">
              <th class="text-left py-3 px-4 text-sm font-medium text-gray-400">时间</th>
              <th class="text-left py-3 px-4 text-sm font-medium text-gray-400">区域</th>
              <th class="text-left py-3 px-4 text-sm font-medium text-gray-400">目标ID</th>
              <th class="text-left py-3 px-4 text-sm font-medium text-gray-400">违规类型</th>
              <th class="text-left py-3 px-4 text-sm font-medium text-gray-400">级别</th>
              <th class="text-left py-3 px-4 text-sm font-medium text-gray-400">快照</th>
            </tr>
          </thead>
          <tbody>
            <tr 
              v-for="alert in store.alerts" 
              :key="alert.alert_id"
              class="border-b border-dark-700 hover:bg-dark-700/50"
            >
              <td class="py-3 px-4 text-sm text-gray-300">
                {{ formatDateTime(alert.timestamp) }}
              </td>
              <td class="py-3 px-4 text-sm text-gray-300">
                {{ alert.zone_name || alert.zone_id || '-' }}
              </td>
              <td class="py-3 px-4 text-sm text-gray-300">
                {{ alert.track_id || '-' }}
              </td>
              <td class="py-3 px-4 text-sm text-gray-300">
                {{ alert.violation_type === 'intrusion' ? '区域入侵' : '越界' }}
              </td>
              <td class="py-3 px-4">
                <span class="badge" :class="{
                  'badge-danger': alert.alert_level === 'critical',
                  'badge-warning': alert.alert_level === 'warning',
                  'badge-info': alert.alert_level === 'info'
                }">
                  {{ alert.alert_level === 'critical' ? '严重' : alert.alert_level === 'warning' ? '警告' : '提示' }}
                </span>
              </td>
              <td class="py-3 px-4">
                <img 
                  v-if="alert.snapshot_base64"
                  :src="`data:image/jpeg;base64,${alert.snapshot_base64}`"
                  class="w-16 h-12 object-cover rounded cursor-pointer hover:opacity-80"
                  @click="showSnapshot(alert)"
                  alt="快照"
                />
                <span v-else class="text-xs text-gray-500">无快照</span>
              </td>
            </tr>
          </tbody>
        </table>
        
        <div v-if="store.alerts.length === 0" class="text-center py-12 text-gray-500">
          暂无告警记录
        </div>
      </div>
    </div>
    
    <div 
      v-if="selectedAlert"
      class="fixed inset-0 bg-black/80 flex items-center justify-center z-50"
      @click="selectedAlert = null"
    >
      <div class="bg-dark-800 rounded-lg p-4 max-w-4xl max-h-[90vh] overflow-auto" @click.stop>
        <div class="flex items-center justify-between mb-4">
          <h3 class="text-lg font-semibold text-white">告警详情</h3>
          <button @click="selectedAlert = null" class="text-gray-400 hover:text-white">
            <svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        </div>
        
        <img 
          v-if="selectedAlert.snapshot_base64"
          :src="`data:image/jpeg;base64,${selectedAlert.snapshot_base64}`"
          class="w-full rounded-lg"
          alt="告警快照"
        />
        
        <div class="grid grid-cols-2 gap-4 mt-4 text-sm">
          <div>
            <span class="text-gray-400">告警ID:</span>
            <span class="text-white ml-2">{{ selectedAlert.alert_id }}</span>
          </div>
          <div>
            <span class="text-gray-400">时间:</span>
            <span class="text-white ml-2">{{ formatDateTime(selectedAlert.timestamp) }}</span>
          </div>
          <div>
            <span class="text-gray-400">区域:</span>
            <span class="text-white ml-2">{{ selectedAlert.zone_name || selectedAlert.zone_id }}</span>
          </div>
          <div>
            <span class="text-gray-400">目标ID:</span>
            <span class="text-white ml-2">{{ selectedAlert.track_id }}</span>
          </div>
          <div>
            <span class="text-gray-400">违规类型:</span>
            <span class="text-white ml-2">{{ selectedAlert.violation_type === 'intrusion' ? '区域入侵' : '越界' }}</span>
          </div>
          <div>
            <span class="text-gray-400">告警级别:</span>
            <span class="ml-2 badge" :class="{
              'badge-danger': selectedAlert.alert_level === 'critical',
              'badge-warning': selectedAlert.alert_level === 'warning',
              'badge-info': selectedAlert.alert_level === 'info'
            }">
              {{ selectedAlert.alert_level === 'critical' ? '严重' : selectedAlert.alert_level === 'warning' ? '警告' : '提示' }}
            </span>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { useSecurityStore } from '@/stores/security'

const store = useSecurityStore()
const selectedAlert = ref(null)

const refreshAlerts = async () => {
  await store.fetchAlerts()
  await store.fetchAlertStatistics()
}

const clearAllAlerts = async () => {
  if (confirm('确定要清除所有告警记录吗？')) {
    await store.clearAlerts()
    await store.fetchAlertStatistics()
  }
}

const showSnapshot = (alert) => {
  selectedAlert.value = alert
}

const formatDateTime = (timestamp) => {
  if (!timestamp) return '-'
  const date = new Date(timestamp)
  return date.toLocaleString('zh-CN', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit'
  })
}

onMounted(async () => {
  const ready = await store.waitForBackend(15)
  if (ready) {
    refreshAlerts()
  }
})
</script>
