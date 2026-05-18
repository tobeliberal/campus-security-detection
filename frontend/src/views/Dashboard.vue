<template>
  <div class="grid grid-cols-12 gap-4 h-[calc(100vh-120px)]">
    <div 
      v-if="store.isAlertActive" 
      class="col-span-12 bg-danger/90 text-white px-4 py-3 rounded-lg flex items-center justify-between animate-pulse"
    >
      <div class="flex items-center gap-3">
        <svg class="w-6 h-6 animate-bounce" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
        </svg>
        <div>
          <span class="font-bold text-lg">安全预警！</span>
          <span class="ml-2">
            {{ store.latestAlert?.zone_name || '未知区域' }} 
            检测到
            {{ store.latestAlert?.violation_type === 'fighting' ? '人员斗殴' : store.latestAlert?.violation_type === 'intrusion' ? '人员入侵' : '人员越界' }}
          </span>
        </div>
      </div>
      <button @click="dismissAlert" class="btn btn-sm bg-white/20 hover:bg-white/30 text-white border-0">
        关闭
      </button>
    </div>
    
    <div class="col-span-9 flex flex-col gap-4">
      <div class="card flex-1">
        <div class="card-header">
          <div class="card-title">
            <svg class="w-5 h-5 text-primary-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
            </svg>
            校园安防监控
          </div>
          
          <div class="flex items-center gap-2">
            <button 
              @click="handleStartStop"
              :class="store.streamStatus.is_running ? 'btn-danger' : 'btn-primary'"
              class="btn text-sm"
            >
              {{ store.streamStatus.is_running ? '停止检测' : '启动检测' }}
            </button>
            
            <button 
              v-if="store.streamStatus.is_running"
              @click="handlePauseResume"
              class="btn btn-secondary text-sm"
            >
              {{ store.streamStatus.is_paused ? '恢复' : '暂停' }}
            </button>
            
            <label class="btn btn-secondary text-sm cursor-pointer">
              <svg class="w-4 h-4 mr-1 inline" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
              </svg>
              上传视频
              <input type="file" accept="video/*" @change="handleVideoUpload" class="hidden" />
            </label>
            
            <router-link to="/config" class="btn btn-secondary text-sm">
              配置警戒区
            </router-link>
          </div>
        </div>
        
        <div class="relative flex-1 bg-dark-900 rounded-lg overflow-hidden" style="min-height: 400px;">
          <VideoCanvas 
            :frame="store.currentFrame"
            :tracks="store.tracks"
            :zones="store.zones"
            :violating-tracks="violatingTracks"
            :fight-detections="store.fightDetections"
            :is-drawing="isDrawing"
            :frame-width="store.streamStatus.frame_width"
            :frame-height="store.streamStatus.frame_height"
            @zone-created="handleZoneCreated"
          />
          
          <div v-if="!store.streamStatus.is_running" class="absolute inset-0 flex items-center justify-center bg-dark-900/80">
            <div class="text-center">
              <svg class="w-16 h-16 text-gray-600 mx-auto mb-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
              </svg>
              <p class="text-gray-400 text-lg mb-2">校园安防目标检测系统</p>
              <p class="text-gray-500 text-sm">上传视频文件或点击"启动检测"开始实时监控</p>
              <div class="mt-4 flex gap-3 justify-center">
                <label class="btn btn-primary text-sm cursor-pointer">
                  <svg class="w-4 h-4 mr-1 inline" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
                  </svg>
                  上传视频检测
                  <input type="file" accept="video/*" @change="handleVideoUpload" class="hidden" />
                </label>
                <button @click="handleStartStop" class="btn btn-secondary text-sm">
                  摄像头实时检测
                </button>
              </div>
            </div>
          </div>
          
          <div class="absolute top-4 left-4 flex items-center gap-2">
            <span v-if="store.streamStatus.is_running" class="px-2 py-1 bg-danger/80 text-white text-xs rounded flex items-center gap-1">
              <span class="w-2 h-2 bg-white rounded-full animate-pulse"></span>
              {{ store.streamStatus.source_type === 'video' ? 'VIDEO' : store.streamStatus.source_type === 'camera' ? 'LIVE' : 'DEMO' }}
            </span>
            <span v-else class="px-2 py-1 bg-gray-600 text-white text-xs rounded">
              OFFLINE
            </span>
            
            <span v-if="store.zones.length > 0" class="px-2 py-1 bg-warning/80 text-white text-xs rounded flex items-center gap-1">
              <svg class="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
              </svg>
              {{ store.zones.length }}个警戒区
            </span>
            
            <span v-if="store.fightDetections.length > 0" class="px-2 py-1 bg-danger text-white text-xs rounded flex items-center gap-1 animate-pulse">
              <svg class="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M18.364 18.364A9 9 0 005.636 5.636m12.728 12.728A9 9 0 015.636 5.636m12.728 12.728L5.636 5.636" />
              </svg>
              斗殴 {{ store.fightDetections.length }}
            </span>
            
            <span v-else-if="store.streamStatus.fight_detection_enabled" class="px-2 py-1 bg-success/60 text-white text-xs rounded flex items-center gap-1">
              <svg class="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
              </svg>
              斗殴检测
            </span>
          </div>
          
          <div v-if="violatingTracks.length > 0" class="absolute top-4 right-4 px-3 py-2 bg-danger text-white text-sm rounded-lg flex items-center gap-2 animate-pulse">
            <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
            </svg>
            <span class="font-bold">{{ violatingTracks.length }}</span> 个目标越界！
          </div>
          
          <div class="absolute bottom-4 left-4 text-xs text-gray-400">
            <template v-if="store.streamStatus.source_type === 'video' && store.streamStatus.total_frames > 0">
              进度: {{ store.streamStatus.frame_count }}/{{ store.streamStatus.total_frames }} | 
            </template>
            分辨率: {{ store.streamStatus.frame_width }}x{{ store.streamStatus.frame_height }} | 
            FPS: {{ store.streamStatus.fps }}
          </div>
          
          <div v-if="isUploading" class="absolute inset-0 flex items-center justify-center bg-dark-900/80 z-10">
            <div class="text-center">
              <div class="animate-spin w-12 h-12 border-4 border-primary-500 border-t-transparent rounded-full mx-auto mb-4"></div>
              <p class="text-white">正在上传视频...</p>
              <p class="text-gray-400 text-sm mt-1">{{ uploadProgress }}</p>
            </div>
          </div>
        </div>
      </div>
      
      <div class="grid grid-cols-4 gap-4">
        <div class="stat-card">
          <div class="stat-icon bg-primary-500/20 text-primary-500">
            <svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M17 20h5v-2a3 3 0 00-5.356-1.857M17 20H7m10 0v-2c0-.656-.126-1.283-.356-1.857M7 20H2v-2a3 3 0 015.356-1.857M7 20v-2c0-.656.126-1.283.356-1.857m0 0a5.002 5.002 0 019.288 0M15 7a3 3 0 11-6 0 3 3 0 016 0zm6 3a2 2 0 11-4 0 2 2 0 014 0zM7 10a2 2 0 11-4 0 2 2 0 014 0z" />
            </svg>
          </div>
          <div class="stat-content">
            <div class="stat-value">{{ store.streamStatus.active_tracks }}</div>
            <div class="stat-label">检测目标数</div>
          </div>
        </div>
        
        <div class="stat-card" :class="{ 'animate-pulse bg-danger/10': violatingTracks.length > 0 }">
          <div class="stat-icon bg-danger/20 text-danger">
            <svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
            </svg>
          </div>
          <div class="stat-content">
            <div class="stat-value text-danger">{{ violatingTracks.length }}</div>
            <div class="stat-label">越界目标</div>
          </div>
        </div>
        
        <div class="stat-card">
          <div class="stat-icon bg-warning/20 text-warning">
            <svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 20l-5.447-2.724A1 1 0 013 16.382V5.618a1 1 0 011.447-.894L9 7m0 13l6-3m-6 3V7m6 10l4.553 2.276A1 1 0 0021 18.382V7.618a1 1 0 00-.553-.894L15 4m0 13V4m0 0L9 7" />
            </svg>
          </div>
          <div class="stat-content">
            <div class="stat-value">{{ store.zones.length }}</div>
            <div class="stat-label">警戒区域</div>
          </div>
        </div>
        
        <div class="stat-card">
          <div class="stat-icon bg-success/20 text-success">
            <svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
          </div>
          <div class="stat-content">
            <div class="stat-value">{{ Math.floor(store.streamStatus.elapsed_time) }}s</div>
            <div class="stat-label">运行时长</div>
          </div>
        </div>
        
      </div>
    </div>
    
    <div class="col-span-3 flex flex-col gap-4">
      <div class="card flex-1">
        <div class="card-header">
          <div class="card-title">
            <svg class="w-5 h-5 text-danger" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 17h5l-1.405-1.405A2.032 2.032 0 0118 14.158V11a6.002 6.002 0 00-4-5.659V5a2 2 0 10-4 0v.341C7.67 6.165 6 8.388 6 11v3.159c0 .538-.214 1.055-.595 1.436L4 17h5m6 0v1a3 3 0 11-6 0v-1m6 0H9" />
            </svg>
            实时告警
          </div>
          <span class="badge badge-danger">{{ store.alerts.length }}</span>
        </div>
        
        <div class="space-y-3 max-h-[400px] overflow-y-auto">
          <div 
            v-for="alert in store.alerts.slice(0, 10)" 
            :key="alert.alert_id"
            class="p-3 bg-dark-700 rounded-lg border-l-4"
            :class="{
              'border-danger animate-pulse': alert.alert_level === 'critical' || alert.alert_level === 4,
              'border-warning': alert.alert_level === 'warning' || alert.alert_level === 3,
              'border-info': alert.alert_level === 'info' || alert.alert_level === 2
            }"
          >
            <div class="flex items-start justify-between mb-2">
              <span class="badge" :class="{
                'badge-danger': alert.alert_level === 'critical' || alert.alert_level === 4,
                'badge-warning': alert.alert_level === 'warning' || alert.alert_level === 3,
                'badge-info': alert.alert_level === 'info' || alert.alert_level === 2
              }">
                {{ getAlertLevelText(alert.alert_level) }}
              </span>
              <span class="text-xs text-gray-500">{{ formatTime(alert.timestamp) }}</span>
            </div>
            <p class="text-sm text-white font-medium">{{ alert.zone_name || '未知区域' }}</p>
            <p class="text-xs text-gray-400 mt-1">
              <template v-if="alert.violation_type === 'fighting' && alert.fight_info">
                <span class="inline-flex items-center gap-1">
                  <svg class="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z" />
                  </svg>
                  目标ID: {{ alert.fight_info.person_a_id }} / {{ alert.fight_info.person_b_id }}
                </span>
                <span class="mx-2">|</span>
                <span>斗殴</span>
              </template>
              <template v-else>
                <span class="inline-flex items-center gap-1">
                  <svg class="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z" />
                  </svg>
                  目标ID: {{ alert.track_id || '-' }}
                </span>
                <span class="mx-2">|</span>
                <span>{{ alert.violation_type === 'intrusion' ? '入侵' : '越界' }}</span>
              </template>
            </p>
          </div>
          
          <div v-if="store.alerts.length === 0" class="text-center py-8 text-gray-500">
            <svg class="w-12 h-12 mx-auto mb-2 opacity-50" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
            <p>暂无告警记录</p>
            <p class="text-xs mt-1">系统运行正常</p>
          </div>
        </div>
      </div>
      
      <div class="card">
        <div class="card-header">
          <div class="card-title">
            <svg class="w-5 h-5 text-info" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z" />
            </svg>
            IoT设备状态
          </div>
        </div>
        
        <div class="space-y-3">
          <div 
            v-for="(device, key) in store.iotStatus" 
            :key="key"
            class="flex items-center justify-between p-3 bg-dark-700 rounded-lg"
          >
            <div class="flex items-center gap-3">
              <span class="status-dot" :class="{
                'online': device.status === 'online',
                'offline': device.status === 'offline',
                'warning animate-pulse': device.status === 'active'
              }"></span>
              <div>
                <p class="text-sm text-white">{{ device.device_name }}</p>
                <p class="text-xs text-gray-500">{{ device.device_id }}</p>
              </div>
            </div>
            <span class="badge" :class="{
              'badge-success': device.status === 'online',
              'badge-danger': device.status === 'offline',
              'badge-warning': device.status === 'active'
            }">
              {{ device.status === 'online' ? '在线' : device.status === 'offline' ? '离线' : '报警中' }}
            </span>
          </div>
        </div>
        
        <button 
          @click="handleStopAlarm"
          class="btn btn-danger w-full mt-4 text-sm"
        >
          <svg class="w-4 h-4 mr-1" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5.586 15H4a1 1 0 01-1-1v-4a1 1 0 011-1h1.586l4.707-4.707C10.923 3.663 12 4.109 12 5v14c0 .891-1.077 1.337-1.707.707L5.586 15z" />
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M17 14l2-2m0 0l2-2m-2 2l-2-2m2 2l2 2" />
          </svg>
          停止所有报警
        </button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted, watch } from 'vue'
import { useSecurityStore } from '@/stores/security'
import VideoCanvas from '@/components/VideoCanvas.vue'

const store = useSecurityStore()
const isDrawing = ref(false)
const violatingTracks = ref([])
const isUploading = ref(false)
const uploadProgress = ref('')

watch(() => store.tracks, (tracks) => {
  if (!store.zones.length) {
    violatingTracks.value = []
    return
  }
  
  const violating = []
  for (const track of tracks) {
    let point = track.bottom_center || track.center
    if (!point) continue
    
    let x, y
    if (Array.isArray(point)) {
      x = point[0]
      y = point[1]
    } else if (typeof point === 'object') {
      x = point.x
      y = point.y
    } else {
      continue
    }
    
    for (const zone of store.zones) {
      if (isPointInZone([x, y], zone)) {
        violating.push({
          ...track,
          zone_name: zone.name,
          zone_id: zone.zone_id
        })
        break
      }
    }
  }
  
  violatingTracks.value = violating
}, { deep: true })

const isPointInZone = (point, zone) => {
  if (!zone.points || zone.points.length < 2) return false
  
  const x = point[0]
  const y = point[1]
  const points = zone.points
  
  if (zone.zone_type === 'line' && points.length >= 2) {
    let minDist = Infinity
    for (let i = 0; i < points.length - 1; i++) {
      const dist = pointToSegmentDist(x, y, points[i][0], points[i][1], points[i+1][0], points[i+1][1])
      minDist = Math.min(minDist, dist)
    }
    return minDist < 0.02
  }
  
  if (points.length < 3) return false
  
  let inside = false
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const xi = points[i][0], yi = points[i][1]
    const xj = points[j][0], yj = points[j][1]
    
    if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) {
      inside = !inside
    }
  }
  
  return inside
}

const pointToSegmentDist = (px, py, x1, y1, x2, y2) => {
  const dx = x2 - x1
  const dy = y2 - y1
  const lenSq = dx * dx + dy * dy
  if (lenSq === 0) return Math.sqrt((px - x1) ** 2 + (py - y1) ** 2)
  let t = ((px - x1) * dx + (py - y1) * dy) / lenSq
  t = Math.max(0, Math.min(1, t))
  const projX = x1 + t * dx
  const projY = y1 + t * dy
  return Math.sqrt((px - projX) ** 2 + (py - projY) ** 2)
}

const dismissAlert = () => {
  store.dismissAlert()
}

const handleStartStop = async () => {
  try {
    if (store.streamStatus.is_running) {
      await store.stopStream()
      violatingTracks.value = []
    } else {
      await store.startStream()
    }
  } catch (error) {
    console.error('Failed to toggle stream:', error)
  }
}

const handlePauseResume = async () => {
  try {
    if (store.streamStatus.is_paused) {
      await store.resumeStream()
    } else {
      await store.pauseStream()
    }
  } catch (error) {
    console.error('Failed to toggle pause:', error)
  }
}

const handleVideoUpload = async (event) => {
  const file = event.target.files[0]
  if (!file) return
  
  const allowedTypes = ['video/mp4', 'video/avi', 'video/quicktime', 'video/x-msvideo', 'video/x-matroska', 'video/webm']
  if (!allowedTypes.includes(file.type) && !file.name.match(/\.(mp4|avi|mov|mkv|flv|wmv|webm)$/i)) {
    alert('不支持的视频格式，请上传 MP4/AVI/MOV/MKV/WebM 格式的视频')
    return
  }
  
  isUploading.value = true
  uploadProgress.value = `准备上传: ${file.name} (${(file.size / 1024 / 1024).toFixed(1)}MB)`
  
  try {
    if (store.streamStatus.is_running) {
      await store.stopStream()
      violatingTracks.value = []
    }
    
    uploadProgress.value = `正在上传: ${file.name}...`
    const result = await store.uploadVideo(file)
    
    if (result.success) {
      uploadProgress.value = '上传成功，正在启动检测...'
      const startResult = await store.startVideoAnalysis(result.data.path)
      if (startResult && !startResult.success) {
        alert('启动检测失败: ' + (startResult.message || '无法打开视频文件'))
      }
    } else {
      alert('上传失败: ' + (result.message || '未知错误'))
    }
  } catch (error) {
    console.error('视频上传失败:', error)
    const msg = error.response?.data?.detail || error.response?.data?.message || error.message
    alert('视频上传失败: ' + msg)
  } finally {
    isUploading.value = false
    uploadProgress.value = ''
    event.target.value = ''
  }
}

const handleStopAlarm = async () => {
  try {
    await store.stopIoTAlarm()
    store.dismissAlert()
    violatingTracks.value = []
  } catch (error) {
    console.error('Failed to stop alarm:', error)
  }
}

const handleZoneCreated = async (zone) => {
  try {
    await store.createZone(zone)
  } catch (error) {
    console.error('Failed to create zone:', error)
  }
}

const formatTime = (timestamp) => {
  if (!timestamp) return ''
  const date = new Date(timestamp)
  return date.toLocaleTimeString('zh-CN', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit'
  })
}

const getAlertLevelText = (level) => {
  const levels = {
    'critical': '严重',
    'warning': '警告',
    'info': '提示',
    4: '严重',
    3: '警告',
    2: '提示',
    1: '低'
  }
  return levels[level] || '未知'
}

onMounted(async () => {
  const ready = await store.waitForBackend(15)
  if (ready) {
    try {
      await store.clearAlerts()
    } catch (e) {
      console.log('[前端] 清空告警失败')
    }
    try {
      await store.fetchZones()
    } catch (e) {
      console.log('[前端] 获取区域失败')
    }
    store.connectVideoWebSocket()
    store.connectAlertWebSocket()
  } else {
    console.error('[前端] 后端服务未就绪，请确保后端已启动')
  }
})

onUnmounted(() => {
  store.disconnectWebSockets()
})
</script>

<style scoped>
.animate-pulse {
  animation: pulse 1s cubic-bezier(0.4, 0, 0.6, 1) infinite;
}

@keyframes pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.7; }
}

.animate-bounce {
  animation: bounce 1s infinite;
}

@keyframes bounce {
  0%, 100% {
    transform: translateY(-25%);
    animation-timing-function: cubic-bezier(0.8, 0, 1, 1);
  }
  50% {
    transform: translateY(0);
    animation-timing-function: cubic-bezier(0, 0, 0.2, 1);
  }
}
</style>
