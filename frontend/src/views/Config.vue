<template>
  <div class="grid grid-cols-12 gap-4 h-[calc(100vh-120px)]">
    <div class="col-span-8">
      <div class="card h-full">
        <div class="card-header">
          <div class="flex items-center gap-3">
            <router-link to="/" class="btn btn-secondary text-sm">
              <svg class="w-4 h-4 mr-1" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M10 19l-7-7m0 0l7-7m-7 7h18" />
              </svg>
              返回主页
            </router-link>
            <div class="card-title">
              <svg class="w-5 h-5 text-primary-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M11 5H6a2 2 0 00-2 2v11a2 2 0 002 2h11a2 2 0 002-2v-5m-1.414-9.414a2 2 0 112.828 2.828L11.828 15H9v-2.828l8.586-8.586z" />
              </svg>
              绘制警戒区域
            </div>
          </div>
          
          <div class="flex items-center gap-2">
            <select v-model="zoneType" class="input w-32 text-sm">
              <option value="polygon">多边形区域</option>
              <option value="line">警戒线</option>
            </select>
            
            <select v-model="alertLevel" class="input w-32 text-sm">
              <option value="warning">警告</option>
              <option value="critical">严重</option>
              <option value="info">提示</option>
            </select>
            
            <button 
              @click="toggleDrawing"
              :class="isDrawing ? 'btn-danger' : 'btn-primary'"
              class="btn text-sm"
            >
              {{ isDrawing ? '取消绘制' : '开始绘制' }}
            </button>
            
            <button 
              @click="clearPoints"
              class="btn btn-secondary text-sm"
              :disabled="currentPoints.length === 0"
            >
              清除
            </button>
            
            <button 
              @click="saveZone"
              class="btn btn-primary text-sm"
              :disabled="currentPoints.length < (zoneType === 'polygon' ? 3 : 2)"
            >
              保存区域
            </button>
          </div>
        </div>
        
        <div class="relative flex-1 bg-dark-900 rounded-lg overflow-hidden" style="min-height: 500px;">
          <VideoCanvas 
            :frame="store.currentFrame"
            :tracks="[]"
            :zones="store.zones"
            :fight-detections="store.fightDetections"
            :is-drawing="isDrawing"
            :drawing-points="currentPoints"
            :zone-type="zoneType"
            :frame-width="store.streamStatus.frame_width"
            :frame-height="store.streamStatus.frame_height"
            @point-added="addPoint"
            @drawing-cancelled="cancelDrawing"
          />
          
          <div v-if="!store.currentFrame && !store.streamStatus.is_running" class="absolute inset-0 flex items-center justify-center bg-dark-900/80">
            <div class="text-center">
              <svg class="w-16 h-16 text-gray-600 mx-auto mb-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
              </svg>
              <p class="text-gray-400 mb-2">需要先启动视频才能绘制警戒区</p>
              <button @click="startPreview" class="btn btn-primary text-sm">
                启动视频预览
              </button>
            </div>
          </div>
          
          <div class="absolute top-4 left-4 bg-dark-800/90 px-4 py-2 rounded-lg text-sm">
            <p class="text-gray-400">
              {{ isDrawing ? '点击画面添加点，右键完成绘制' : '点击"开始绘制"在画面上绘制警戒区域' }}
            </p>
            <p class="text-xs text-gray-500 mt-1">
              当前已添加 {{ currentPoints.length }} 个点
            </p>
          </div>
        </div>
      </div>
    </div>
    
    <div class="col-span-4 flex flex-col gap-4">
      <div class="card flex-1">
        <div class="card-header">
          <div class="card-title">
            <svg class="w-5 h-5 text-warning" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 20l-5.447-2.724A1 1 0 013 16.382V5.618a1 1 0 011.447-.894L9 7m0 13l6-3m-6 3V7m6 10l4.553 2.276A1 1 0 0021 18.382V7.618a1 1 0 00-.553-.894L15 4m0 13V4m0 0L9 7" />
            </svg>
            已配置区域
          </div>
          <span class="badge badge-warning">{{ store.zones.length }}</span>
        </div>
        
        <div class="space-y-3 max-h-[calc(50vh-120px)] overflow-y-auto">
          <div 
            v-for="zone in store.zones" 
            :key="zone.zone_id"
            class="p-4 bg-dark-700 rounded-lg"
          >
            <div class="flex items-start justify-between mb-2">
              <div>
                <h4 class="text-white font-medium">{{ zone.name || `区域 ${zone.zone_id}` }}</h4>
                <p class="text-xs text-gray-500">{{ zone.zone_id }}</p>
              </div>
              <span class="badge" :class="{
                'badge-danger': zone.alert_level === 'critical',
                'badge-warning': zone.alert_level === 'warning',
                'badge-info': zone.alert_level === 'info'
              }">
                {{ zone.alert_level === 'critical' ? '严重' : zone.alert_level === 'warning' ? '警告' : '提示' }}
              </span>
            </div>
            
            <div class="flex items-center gap-4 text-xs text-gray-400 mb-3">
              <span class="flex items-center gap-1">
                <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 5a1 1 0 011-1h14a1 1 0 011 1v2a1 1 0 01-1 1H5a1 1 0 01-1-1V5zM4 13a1 1 0 011-1h6a1 1 0 011 1v6a1 1 0 01-1 1H5a1 1 0 01-1-1v-6z" />
                </svg>
                {{ zone.zone_type === 'polygon' ? '多边形区域' : '警戒线' }}
              </span>
              <span class="flex items-center gap-1">
                <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M17.657 16.657L13.414 20.9a1.998 1.998 0 01-2.827 0l-4.244-4.243a8 8 0 1111.314 0z" />
                </svg>
                {{ zone.points.length }} 个顶点
              </span>
            </div>
            
            <div class="flex items-center gap-2">
              <button 
                @click="editZone(zone)"
                class="btn btn-secondary text-xs flex-1"
              >
                编辑
              </button>
              <button 
                @click="deleteZone(zone.zone_id)"
                class="btn btn-danger text-xs flex-1"
              >
                删除
              </button>
            </div>
          </div>
          
          <div v-if="store.zones.length === 0" class="text-center py-8 text-gray-500">
            暂无配置的警戒区域
          </div>
        </div>
      </div>
      
      <div class="card">
        <div class="card-header">
          <div class="card-title">
            <svg class="w-5 h-5 text-danger" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M18.364 18.364A9 9 0 005.636 5.636m12.728 12.728A9 9 0 015.636 5.636m12.728 12.728L5.636 5.636" />
            </svg>
            斗殴检测
          </div>
          <button 
            @click="toggleFightDetection"
            :class="fightEnabled ? 'btn-danger' : 'btn-success'"
            class="btn text-xs"
          >
            {{ fightEnabled ? '禁用' : '启用' }}
          </button>
        </div>
        
        <div class="space-y-3">
          <div class="flex items-center justify-between p-3 bg-dark-700 rounded-lg">
            <span class="text-sm text-gray-300">检测状态</span>
            <span class="badge" :class="fightEnabled ? 'badge-success' : 'badge-secondary'">
              {{ fightEnabled ? '已启用' : '已禁用' }}
            </span>
          </div>
          
          <div class="flex items-center justify-between p-3 bg-dark-700 rounded-lg">
            <span class="text-sm text-gray-300">模型状态</span>
            <span class="badge" :class="store.streamStatus.fight_model_loaded ? 'badge-success' : 'badge-warning'">
              {{ store.streamStatus.fight_model_loaded ? '已加载' : '未加载' }}
            </span>
          </div>
          
          <div class="p-3 bg-dark-700 rounded-lg">
            <div class="flex items-center justify-between mb-2">
              <span class="text-sm text-gray-300">手-面距离阈值</span>
              <span class="text-xs text-primary-400">{{ fightConfig.hand_face_distance_threshold }}</span>
            </div>
            <input 
              type="range" 
              v-model.number="fightConfig.hand_face_distance_threshold" 
              min="0.15" max="0.6" step="0.05"
              class="w-full h-1 bg-dark-600 rounded-lg appearance-none cursor-pointer accent-primary-500"
              @change="updateFightConfig"
            />
            <div class="flex justify-between text-xs text-gray-500 mt-1">
              <span>严格 0.15</span>
              <span>宽松 0.60</span>
            </div>
          </div>
          
          <div class="p-3 bg-dark-700 rounded-lg">
            <div class="flex items-center justify-between mb-2">
              <span class="text-sm text-gray-300">关键点置信度</span>
              <span class="text-xs text-primary-400">{{ fightConfig.keypoint_confidence_threshold }}</span>
            </div>
            <input 
              type="range" 
              v-model.number="fightConfig.keypoint_confidence_threshold" 
              min="0.3" max="0.8" step="0.05"
              class="w-full h-1 bg-dark-600 rounded-lg appearance-none cursor-pointer accent-primary-500"
              @change="updateFightConfig"
            />
          </div>
          
          <div class="p-3 bg-dark-700 rounded-lg">
            <div class="flex items-center justify-between mb-2">
              <span class="text-sm text-gray-300">连续触发帧数</span>
              <span class="text-xs text-primary-400">{{ fightConfig.min_continuous_frames }}</span>
            </div>
            <input 
              type="range" 
              v-model.number="fightConfig.min_continuous_frames" 
              min="3" max="15" step="1"
              class="w-full h-1 bg-dark-600 rounded-lg appearance-none cursor-pointer accent-primary-500"
              @change="updateFightConfig"
            />
            <div class="flex justify-between text-xs text-gray-500 mt-1">
              <span>敏感 3帧</span>
              <span>稳定 15帧</span>
            </div>
          </div>
          
          <div v-if="store.fightDetections.length > 0" class="p-3 bg-danger/20 border border-danger/30 rounded-lg">
            <div class="flex items-center gap-2 mb-2">
              <span class="w-2 h-2 bg-danger rounded-full animate-pulse"></span>
              <span class="text-sm text-danger font-medium">检测到斗殴行为！</span>
            </div>
            <div v-for="fight in store.fightDetections" :key="fight.person_a_id" class="text-xs text-gray-300">
              人员 {{ fight.person_a_id }} 与 {{ fight.person_b_id }} | 
              距离: {{ fight.hand_face_distance?.toFixed(3) }} | 
              连续: {{ fight.continuous_frames }}帧
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted } from 'vue'
import { useSecurityStore } from '@/stores/security'
import VideoCanvas from '@/components/VideoCanvas.vue'

const store = useSecurityStore()

const isDrawing = ref(false)
const currentPoints = ref([])
const zoneType = ref('polygon')
const alertLevel = ref('warning')
const zoneName = ref('')
const editingZoneId = ref(null)

const fightConfig = ref({ ...store.fightConfig })
const fightEnabled = computed(() => store.fightConfig.enabled)

const startPreview = async () => {
  try {
    await store.startStream()
    store.connectVideoWebSocket()
  } catch (error) {
    console.error('启动预览失败:', error)
  }
}

const toggleDrawing = () => {
  isDrawing.value = !isDrawing.value
  if (!isDrawing.value) {
    currentPoints.value = []
    editingZoneId.value = null
  }
}

const addPoint = (point) => {
  currentPoints.value.push(point)
}

const clearPoints = () => {
  currentPoints.value = []
}

const cancelDrawing = () => {
  isDrawing.value = false
  currentPoints.value = []
  editingZoneId.value = null
}

const saveZone = async () => {
  if (currentPoints.value.length < (zoneType.value === 'polygon' ? 3 : 2)) {
    return
  }
  
  try {
    if (editingZoneId.value) {
      await store.updateZone(editingZoneId.value, {
        points: currentPoints.value,
        zone_type: zoneType.value,
        name: zoneName.value || undefined,
        alert_level: alertLevel.value
      })
    } else {
      const zone = {
        zone_id: `zone_${Date.now()}`,
        points: currentPoints.value,
        zone_type: zoneType.value,
        name: zoneName.value || `警戒区域 ${store.zones.length + 1}`,
        description: '',
        alert_level: alertLevel.value
      }
      await store.createZone(zone)
    }
    currentPoints.value = []
    isDrawing.value = false
    editingZoneId.value = null
  } catch (error) {
    console.error('Failed to save zone:', error)
  }
}

const editZone = (zone) => {
  editingZoneId.value = zone.zone_id
  currentPoints.value = [...zone.points]
  zoneType.value = zone.zone_type
  alertLevel.value = zone.alert_level
  zoneName.value = zone.name
  isDrawing.value = true
}

const deleteZone = async (zoneId) => {
  if (confirm('确定要删除该警戒区域吗？')) {
    try {
      await store.deleteZone(zoneId)
    } catch (error) {
      console.error('Failed to delete zone:', error)
    }
  }
}

const toggleFightDetection = async () => {
  try {
    await store.toggleFightDetection(!fightEnabled.value)
  } catch (error) {
    console.error(error)
  }
}

const updateFightConfig = async () => {
  try {
    await store.updateFightConfig(fightConfig.value)
  } catch (error) {
    console.error(error)
  }
}

onMounted(async () => {
  const ready = await store.waitForBackend(15)
  if (ready) {
    await store.fetchZones()
    try {
      await store.fetchFightConfig()
      fightConfig.value = { ...store.fightConfig }
    } catch (e) {
      // ignore
    }
    store.connectVideoWebSocket()
  }
})

onUnmounted(() => {
  store.disconnectWebSockets()
})
</script>
