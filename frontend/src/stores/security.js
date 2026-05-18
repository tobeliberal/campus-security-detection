import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import axios from 'axios'

const API_BASE = '/api'

const apiClient = axios.create({
  baseURL: API_BASE,
  timeout: 30000
})

apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.code === 'ERR_NETWORK' || error.code === 'ECONNREFUSED') {
      console.log('[前端] 后端服务未就绪，请确保后端已启动')
    }
    return Promise.reject(error)
  }
)

export const useSecurityStore = defineStore('security', () => {
  const backendReady = ref(false)
  const streamStatus = ref({
    is_running: false,
    is_paused: false,
    source: '',
    demo_mode: false,
    frame_width: 1920,
    frame_height: 1080,
    fps: 25,
    frame_count: 0,
    elapsed_time: 0,
    active_tracks: 0,
    websocket_clients: 0,
    fight_detection_enabled: false,
    fight_model_loaded: false,
    active_fights: 0
  })

  const currentFrame = ref(null)
  const tracks = ref([])
  const detections = ref([])
  const zones = ref([])
  const alerts = ref([])
  const alertStatistics = ref({
    total: 0,
    by_level: {},
    by_type: {},
    by_zone: {}
  })

  const iotStatus = ref({
    alarm: { device_id: 'alarm-001', device_name: '报警器', status: 'online' },
    camera: { device_id: 'cam-001', device_name: '主摄像头', status: 'online' }
  })
  const iotHistory = ref([])

  const isAlertActive = ref(false)
  const latestAlert = ref(null)

  const fightDetections = ref([])
  const fightConfig = ref({
    enabled: true,
    hand_face_distance_threshold: 0.6,
    keypoint_confidence_threshold: 0.1,
    max_person_distance_ratio: 2.5,
    min_continuous_frames: 5,
    alert_cooldown_frames: 30,
    low_alert_frames: 3,
    medium_alert_frames: 5,
    high_alert_frames: 10
  })

  const videoWs = ref(null)
  const alertWs = ref(null)
  const wsConnected = ref(false)
  const alertWsConnected = ref(false)

  let alertPollingTimer = null
  let _videoReconnectTimer = null
  let _alertReconnectTimer = null

  const isConnected = computed(() => wsConnected.value)

  let _lastPopupTime = 0
  const _popupCooldownMs = 30000
  let _dismissedZoneIds = {}

  function _getWsBaseUrl() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    return `${protocol}//${window.location.host}`
  }

  async function checkBackendHealth() {
    try {
      const response = await axios.get('/health', { timeout: 3000 })
      if (response.status === 200) {
        backendReady.value = true
        return true
      }
    } catch (e) {
      backendReady.value = false
    }
    return false
  }

  async function waitForBackend(maxRetries = 30) {
    for (let i = 0; i < maxRetries; i++) {
      if (await checkBackendHealth()) {
        console.log('[前端] 后端服务已就绪')
        return true
      }
      await new Promise(r => setTimeout(r, 1000))
    }
    console.log('[前端] 后端服务等待超时')
    return false
  }

  async function fetchStreamStatus() {
    try {
      const response = await apiClient.get('/stream/status')
      if (response.data.success) {
        streamStatus.value = { ...streamStatus.value, ...response.data.data }
      }
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function startStream(config = {}) {
    try {
      const response = await apiClient.post('/stream/start', config)
      if (response.data.success) {
        await fetchStreamStatus()
      }
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function uploadVideo(file) {
    try {
      const formData = new FormData()
      formData.append('file', file)
      const response = await apiClient.post('/stream/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 300000
      })
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function fetchUploadedVideos() {
    try {
      const response = await apiClient.get('/stream/videos')
      if (response.data.success) {
        return response.data.data || []
      }
      return []
    } catch (error) {
      return []
    }
  }

  async function deleteVideo(filename) {
    try {
      const response = await apiClient.delete(`/stream/videos/${filename}`)
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function startVideoAnalysis(videoPath) {
    try {
      const response = await apiClient.post('/stream/start', {
        source: videoPath
      })
      if (response.data.success) {
        await fetchStreamStatus()
      }
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function stopStream() {
    try {
      const response = await apiClient.post('/stream/stop')
      if (response.data.success) {
        streamStatus.value.is_running = false
        currentFrame.value = null
        tracks.value = []
        fightDetections.value = []
        streamStatus.value.active_fights = 0
      }
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function pauseStream() {
    try {
      const response = await apiClient.post('/stream/pause')
      if (response.data.success) {
        streamStatus.value.is_paused = true
      }
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function resumeStream() {
    try {
      const response = await apiClient.post('/stream/resume')
      if (response.data.success) {
        streamStatus.value.is_paused = false
      }
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function fetchZones() {
    try {
      const response = await apiClient.get('/zones')
      if (response.data.success && response.data.data) {
        zones.value = response.data.data
      }
      return response.data
    } catch (error) {
      zones.value = []
      throw error
    }
  }

  async function createZone(zone) {
    try {
      const response = await apiClient.post('/zones', zone)
      await fetchZones()
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function updateZone(zoneId, data) {
    try {
      const response = await apiClient.put(`/zones/${zoneId}`, data)
      await fetchZones()
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function deleteZone(zoneId) {
    try {
      const response = await apiClient.delete(`/zones/${zoneId}`)
      await fetchZones()
      alerts.value = alerts.value.filter(a => a.zone_id !== zoneId && a.zone_name !== zoneId)
      delete _dismissedZoneIds[zoneId]
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function fetchAlerts(limit = 50, offset = 0, recentMinutes = 60) {
    try {
      const now = new Date()
      const startTime = new Date(now - recentMinutes * 60 * 1000)
      const response = await apiClient.get('/alerts', {
        params: { limit, offset, start_time: startTime.toISOString() }
      })
      if (response.data.success && response.data.data) {
        alerts.value = response.data.data.items || []
      }
      return response.data
    } catch (error) {
      alerts.value = []
      throw error
    }
  }

  async function fetchAlertStatistics() {
    try {
      const response = await apiClient.get('/alerts/statistics/overview')
      if (response.data.success && response.data.data) {
        alertStatistics.value = response.data.data
      }
      return response.data
    } catch (error) {
      alertStatistics.value = { total: 0, by_level: {}, by_type: {}, by_zone: {} }
      throw error
    }
  }

  async function clearAlerts() {
    try {
      const response = await apiClient.delete('/alerts/clear')
      alerts.value = []
      alertStatistics.value = { total: 0, by_level: {}, by_type: {}, by_zone: {} }
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function fetchIoTStatus() {
    try {
      const response = await apiClient.get('/iot/status')
      if (response.data.success && response.data.data) {
        iotStatus.value = response.data.data
      }
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function stopIoTAlarm(deviceId = null) {
    try {
      const response = await apiClient.post('/iot/stop-alarm', null, {
        params: deviceId ? { device_id: deviceId } : {}
      })
      return response.data
    } catch (error) {
      throw error
    }
  }

  function connectVideoWebSocket() {
    if (videoWs.value?.readyState === WebSocket.OPEN) {
      return
    }

    const wsUrl = `${_getWsBaseUrl()}/api/ws/video`

    console.log('连接视频WebSocket:', wsUrl)
    videoWs.value = new WebSocket(wsUrl)

    videoWs.value.onopen = () => {
      console.log('视频WebSocket已连接')
      wsConnected.value = true
    }

    videoWs.value.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data)
        
        if (data.type === 'frame') {
          currentFrame.value = data.data
          tracks.value = data.tracks || []
          detections.value = data.detections || []
          fightDetections.value = data.fight_detections || []
          streamStatus.value.frame_count = data.frame_id
          streamStatus.value.active_tracks = (data.tracks || []).length
          if (data.frame_size) {
            streamStatus.value.frame_width = data.frame_size.width
            streamStatus.value.frame_height = data.frame_size.height
          }
          if (data.fight_detections && data.fight_detections.length > 0) {
            streamStatus.value.active_fights = data.fight_detections.length
          } else {
            streamStatus.value.active_fights = 0
          }
        } else if (data.type === 'pong') {
        }
      } catch (error) {
        console.error('解析视频WebSocket消息失败:', error)
      }
    }

    videoWs.value.onclose = (event) => {
      console.log('视频WebSocket已断开:', event.code, event.reason)
      wsConnected.value = false
      _videoReconnectTimer = setTimeout(() => {
        if (backendReady.value) connectVideoWebSocket()
      }, 3000)
    }

    videoWs.value.onerror = (error) => {
      console.error('视频WebSocket错误:', error)
    }
  }

  function connectAlertWebSocket() {
    if (alertWs.value?.readyState === WebSocket.OPEN) {
      return
    }

    const wsUrl = `${_getWsBaseUrl()}/api/ws/alerts`

    console.log('连接告警WebSocket:', wsUrl)
    
    try {
      alertWs.value = new WebSocket(wsUrl)

      alertWs.value.onopen = () => {
        console.log('告警WebSocket已连接')
        alertWsConnected.value = true
        stopAlertPolling()
      }

      alertWs.value.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data)
          
          if (data.type === 'alert') {
            handleNewAlert(data.data)
          }
        } catch (error) {
          console.error('解析告警WebSocket消息失败:', error)
        }
      }

      alertWs.value.onclose = () => {
        console.log('告警WebSocket已断开')
        alertWsConnected.value = false
        startAlertPolling()
        _alertReconnectTimer = setTimeout(() => {
          if (backendReady.value) connectAlertWebSocket()
        }, 3000)
      }

      alertWs.value.onerror = (error) => {
        console.error('告警WebSocket错误:', error, '启动轮询模式')
        alertWsConnected.value = false
        startAlertPolling()
      }
    } catch (e) {
      console.error('创建告警WebSocket失败:', e)
      alertWsConnected.value = false
      startAlertPolling()
    }
  }

  function startAlertPolling() {
    if (alertPollingTimer) return
    
    console.log('[前端] 启动告警轮询模式（仅更新列表，不触发弹窗）')
    alertPollingTimer = setInterval(async () => {
      if (!backendReady.value) return
      try {
        await fetchAlerts(10, 0, 5)
      } catch (e) {
      }
    }, 2000)
  }

  function stopAlertPolling() {
    if (alertPollingTimer) {
      clearInterval(alertPollingTimer)
      alertPollingTimer = null
      console.log('[前端] 停止告警轮询模式')
    }
  }

  function handleNewAlert(alert) {
    const zoneId = alert.zone_id
    const zoneName = alert.zone_name
    const violationType = alert.violation_type

    if (violationType !== 'fighting') {
      const zoneExists = zones.value.some(z => z.zone_id === zoneId || z.name === zoneName)
      if (!zoneExists && zones.value.length > 0) {
        console.log('[前端] 区域已删除，忽略告警:', zoneId || zoneName)
        return
      }
    }
    
    const exists = alerts.value.some(a => a.alert_id === alert.alert_id)
    if (!exists) {
      alerts.value.unshift(alert)
      if (alerts.value.length > 100) {
        alerts.value.pop()
      }
    }

    _updateStatistics(alert)

    const now = Date.now()
    
    if (_dismissedZoneIds[zoneId]) {
      console.log('[前端] 该区域告警已被用户关闭，不弹窗:', zoneId)
      return
    }
    
    if (now - _lastPopupTime < _popupCooldownMs) {
      console.log('[前端] 弹窗冷却中，跳过弹窗，剩余:', Math.round((_popupCooldownMs - (now - _lastPopupTime)) / 1000), '秒')
      return
    }
    
    _lastPopupTime = now
    latestAlert.value = alert
    isAlertActive.value = true
    console.log('[前端] 触发告警弹窗:', alert.alert_id, zoneName)
  }
  
  function dismissAlert() {
    if (latestAlert.value) {
      const zoneId = latestAlert.value.zone_id
      _dismissedZoneIds[zoneId] = Date.now()
      console.log('[前端] 用户关闭区域告警:', zoneId)
    }
    isAlertActive.value = false
    
    const now = Date.now()
    for (const zid in _dismissedZoneIds) {
      if (now - _dismissedZoneIds[zid] > 120000) {
        delete _dismissedZoneIds[zid]
      }
    }
  }

  function _updateStatistics(alert) {
    alertStatistics.value.total += 1
    
    const level = alert.alert_level || 'unknown'
    alertStatistics.value.by_level[level] = (alertStatistics.value.by_level[level] || 0) + 1
    
    const vtype = alert.violation_type || 'unknown'
    alertStatistics.value.by_type[vtype] = (alertStatistics.value.by_type[vtype] || 0) + 1
    
    const zone = alert.zone_name || alert.zone_id || 'unknown'
    alertStatistics.value.by_zone[zone] = (alertStatistics.value.by_zone[zone] || 0) + 1
  }

  function playAlertSound() {
    try {
      const audioContext = new (window.AudioContext || window.webkitAudioContext)()
      const oscillator = audioContext.createOscillator()
      const gainNode = audioContext.createGain()

      oscillator.connect(gainNode)
      gainNode.connect(audioContext.destination)

      oscillator.frequency.value = 800
      oscillator.type = 'sine'

      gainNode.gain.setValueAtTime(0.3, audioContext.currentTime)
      gainNode.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + 0.5)

      oscillator.start(audioContext.currentTime)
      oscillator.stop(audioContext.currentTime + 0.5)
    } catch (error) {
      console.error('播放告警声音失败:', error)
    }
  }

  async function fetchFightConfig() {
    try {
      const response = await apiClient.get('/fight/config')
      if (response.data.success && response.data.data) {
        fightConfig.value = { ...fightConfig.value, ...response.data.data }
      }
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function updateFightConfig(config) {
    try {
      const response = await apiClient.put('/fight/config', config)
      if (response.data.success) {
        fightConfig.value = { ...fightConfig.value, ...config }
      }
      return response.data
    } catch (error) {
      throw error
    }
  }

  async function toggleFightDetection(enabled) {
    try {
      const response = await apiClient.post('/fight/toggle', null, {
        params: { enabled }
      })
      if (response.data.success) {
        fightConfig.value.enabled = enabled
        streamStatus.value.fight_detection_enabled = enabled
      }
      return response.data
    } catch (error) {
      throw error
    }
  }

  function disconnectWebSockets() {
    if (_videoReconnectTimer) {
      clearTimeout(_videoReconnectTimer)
      _videoReconnectTimer = null
    }
    if (_alertReconnectTimer) {
      clearTimeout(_alertReconnectTimer)
      _alertReconnectTimer = null
    }
    if (videoWs.value) {
      videoWs.value.close()
      videoWs.value = null
    }
    if (alertWs.value) {
      alertWs.value.close()
      alertWs.value = null
    }
    wsConnected.value = false
    alertWsConnected.value = false
    stopAlertPolling()
  }

  return {
    streamStatus,
    currentFrame,
    tracks,
    detections,
    zones,
    alerts,
    alertStatistics,
    iotStatus,
    iotHistory,
    isAlertActive,
    latestAlert,
    isConnected,
    wsConnected,
    alertWsConnected,
    backendReady,
    fightDetections,
    fightConfig,
    checkBackendHealth,
    waitForBackend,
    fetchStreamStatus,
    startStream,
    uploadVideo,
    fetchUploadedVideos,
    deleteVideo,
    startVideoAnalysis,
    stopStream,
    pauseStream,
    resumeStream,
    fetchZones,
    createZone,
    updateZone,
    deleteZone,
    fetchAlerts,
    fetchAlertStatistics,
    clearAlerts,
    fetchIoTStatus,
    stopIoTAlarm,
    dismissAlert,
    connectVideoWebSocket,
    connectAlertWebSocket,
    disconnectWebSockets,
    fetchFightConfig,
    updateFightConfig,
    toggleFightDetection
  }
})
