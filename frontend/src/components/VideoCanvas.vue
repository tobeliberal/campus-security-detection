<template>
  <canvas
    ref="canvasRef"
    class="w-full h-full cursor-crosshair"
    @click="handleClick"
    @contextmenu.prevent="handleRightClick"
    @mousemove="handleMouseMove"
  ></canvas>
</template>

<script setup>
import { ref, watch, onMounted, onUnmounted, nextTick } from 'vue'

const props = defineProps({
  frame: {
    type: String,
    default: null
  },
  tracks: {
    type: Array,
    default: () => []
  },
  zones: {
    type: Array,
    default: () => []
  },
  violatingTracks: {
    type: Array,
    default: () => []
  },
  fightDetections: {
    type: Array,
    default: () => []
  },
  isDrawing: {
    type: Boolean,
    default: false
  },
  drawingPoints: {
    type: Array,
    default: () => []
  },
  zoneType: {
    type: String,
    default: 'polygon'
  },
  frameWidth: {
    type: Number,
    default: 1920
  },
  frameHeight: {
    type: Number,
    default: 1080
  }
})

const emit = defineEmits(['point-added', 'zone-created', 'drawing-cancelled'])

const canvasRef = ref(null)
const imageRef = ref(null)
const mousePos = ref({ x: 0, y: 0 })

const colors = {
  bbox: '#00ff00',
  bboxViolating: '#ff0000',
  trackId: '#00ff00',
  trackIdViolating: '#ff0000',
  center: '#ff0000',
  bottomCenter: '#ff00ff',
  zone: '#ff9800',
  zoneFill: 'rgba(255, 152, 0, 0.15)',
  zoneAlertFill: 'rgba(255, 0, 0, 0.15)',
  drawing: '#3b82f6',
  drawingFill: 'rgba(59, 130, 246, 0.2)',
  fightBox: '#ff4444',
  fightBoxAlt: '#ff8800',
  fightLine: '#ff0000',
  fightFill: 'rgba(255, 0, 0, 0.25)'
}

const drawCanvas = () => {
  const canvas = canvasRef.value
  if (!canvas) return

  const ctx = canvas.getContext('2d')
  const parent = canvas.parentElement
  
  canvas.width = parent.clientWidth
  canvas.height = parent.clientHeight

  ctx.fillStyle = '#0a0e17'
  ctx.fillRect(0, 0, canvas.width, canvas.height)

  if (props.frame && imageRef.value) {
    drawImage(ctx, imageRef.value)
  }

  drawZones(ctx)

  if (props.isDrawing) {
    drawCurrentZone(ctx)
  }

  if (!props.isDrawing) {
    drawTracks(ctx)
  }

  if (props.fightDetections.length > 0) {
    drawFightDetections(ctx)
  }
}

const drawImage = (ctx, img) => {
  const canvas = ctx.canvas
  const scale = Math.min(canvas.width / img.width, canvas.height / img.height)
  const x = (canvas.width - img.width * scale) / 2
  const y = (canvas.height - img.height * scale) / 2
  ctx.drawImage(img, x, y, img.width * scale, img.height * scale)
}

const drawZones = (ctx) => {
  const violatingIds = new Set(props.violatingTracks.map(t => t.track_id))
  const hasViolation = props.violatingTracks.length > 0
  
  props.zones.forEach((zone) => {
    if (!zone.points || zone.points.length < 2) return

    const canvas = ctx.canvas
    const points = zone.points.map(p => ({
      x: p[0] * canvas.width,
      y: p[1] * canvas.height
    }))

    const isAlert = hasViolation && props.violatingTracks.some(
      t => t.zone_id === zone.zone_id
    )

    if (zone.zone_type === 'polygon' && points.length >= 3) {
      ctx.beginPath()
      ctx.moveTo(points[0].x, points[0].y)
      for (let i = 1; i < points.length; i++) {
        ctx.lineTo(points[i].x, points[i].y)
      }
      ctx.closePath()
      
      ctx.fillStyle = isAlert ? colors.zoneAlertFill : colors.zoneFill
      ctx.fill()
      
      ctx.strokeStyle = isAlert ? '#ff0000' : colors.zone
      ctx.lineWidth = isAlert ? 3 : 2
      ctx.stroke()
    } else if (zone.zone_type === 'line' && points.length >= 2) {
      ctx.beginPath()
      ctx.moveTo(points[0].x, points[0].y)
      for (let i = 1; i < points.length; i++) {
        ctx.lineTo(points[i].x, points[i].y)
      }
      ctx.strokeStyle = isAlert ? '#ff0000' : colors.zone
      ctx.lineWidth = isAlert ? 4 : 3
      ctx.stroke()
    }

    ctx.fillStyle = isAlert ? '#ff0000' : colors.zone
    points.forEach(p => {
      ctx.beginPath()
      ctx.arc(p.x, p.y, isAlert ? 5 : 4, 0, Math.PI * 2)
      ctx.fill()
    })

    if (zone.name) {
      const centerX = points.reduce((sum, p) => sum + p.x, 0) / points.length
      const centerY = points.reduce((sum, p) => sum + p.y, 0) / points.length
      
      ctx.font = 'bold 14px sans-serif'
      const textWidth = ctx.measureText(zone.name).width
      
      ctx.fillStyle = isAlert ? 'rgba(255, 0, 0, 0.8)' : 'rgba(255, 152, 0, 0.8)'
      ctx.fillRect(centerX - textWidth/2 - 4, centerY - 10, textWidth + 8, 20)
      
      ctx.fillStyle = '#ffffff'
      ctx.textAlign = 'center'
      ctx.fillText(zone.name, centerX, centerY + 4)
    }
  })
}

const drawCurrentZone = (ctx) => {
  if (props.drawingPoints.length === 0) return

  const canvas = ctx.canvas
  const points = props.drawingPoints.map(p => ({
    x: p[0] * canvas.width,
    y: p[1] * canvas.height
  }))

  ctx.beginPath()
  ctx.moveTo(points[0].x, points[0].y)
  for (let i = 1; i < points.length; i++) {
    ctx.lineTo(points[i].x, points[i].y)
  }

  if (mousePos.value.x > 0 && mousePos.value.y > 0) {
    ctx.lineTo(mousePos.value.x, mousePos.value.y)
  }

  ctx.strokeStyle = colors.drawing
  ctx.lineWidth = 2
  ctx.setLineDash([5, 5])
  ctx.stroke()
  ctx.setLineDash([])

  ctx.fillStyle = colors.drawing
  points.forEach(p => {
    ctx.beginPath()
    ctx.arc(p.x, p.y, 5, 0, Math.PI * 2)
    ctx.fill()
  })
}

const drawTracks = (ctx) => {
  const canvas = ctx.canvas
  const violatingIds = new Set(props.violatingTracks.map(t => t.track_id))

  props.tracks.forEach(track => {
    const bbox = track.bbox
    if (!bbox || bbox.length < 4) return

    const x1 = bbox[0] * canvas.width
    const y1 = bbox[1] * canvas.height
    const x2 = bbox[2] * canvas.width
    const y3 = bbox[3] * canvas.height
    
    const isViolating = violatingIds.has(track.track_id)
    const boxColor = isViolating ? colors.bboxViolating : colors.bbox

    ctx.strokeStyle = boxColor
    ctx.lineWidth = isViolating ? 3 : 2
    ctx.strokeRect(x1, y1, x2 - x1, y3 - y1)

    if (isViolating) {
      ctx.setLineDash([5, 5])
      ctx.strokeRect(x1 - 2, y1 - 2, x2 - x1 + 4, y3 - y1 + 4)
      ctx.setLineDash([])
    }

    const label = `ID:${track.track_id}${isViolating ? ' ⚠️' : ''}`
    ctx.font = 'bold 12px sans-serif'
    const textWidth = ctx.measureText(label).width
    const labelY = y1 > 20 ? y1 - 18 : y3 + 2

    ctx.fillStyle = boxColor
    ctx.fillRect(x1, labelY, textWidth + 8, 18)

    ctx.fillStyle = '#ffffff'
    ctx.textAlign = 'left'
    ctx.fillText(label, x1 + 4, labelY + 13)

    if (track.bottom_center) {
      const bcx = track.bottom_center.x * canvas.width
      const bcy = track.bottom_center.y * canvas.height
      ctx.fillStyle = colors.bottomCenter
      ctx.beginPath()
      ctx.arc(bcx, bcy, isViolating ? 6 : 4, 0, Math.PI * 2)
      ctx.fill()
      
      if (isViolating) {
        ctx.strokeStyle = '#ffffff'
        ctx.lineWidth = 2
        ctx.stroke()
      }
    }
  })
}

const drawFightPerson = (ctx, canvas, bbox, label, strokeColor, labelBgColor) => {
  if (!bbox || bbox.length < 4) return
  const x1 = bbox[0] * canvas.width
  const y1 = bbox[1] * canvas.height
  const x2 = bbox[2] * canvas.width
  const y2 = bbox[3] * canvas.height

  ctx.fillStyle = colors.fightFill
  ctx.fillRect(x1, y1, x2 - x1, y2 - y1)
  ctx.strokeStyle = strokeColor
  ctx.lineWidth = 3
  ctx.setLineDash([8, 4])
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)
  ctx.setLineDash([])

  ctx.font = 'bold 13px sans-serif'
  const textWidth = ctx.measureText(label).width
  const labelY = y1 > 24 ? y1 - 22 : y2 + 2
  ctx.fillStyle = labelBgColor
  ctx.fillRect(x1, labelY, textWidth + 10, 22)
  ctx.fillStyle = '#ffffff'
  ctx.textAlign = 'left'
  ctx.fillText(label, x1 + 5, labelY + 16)
}

const drawFightDetections = (ctx) => {
  const canvas = ctx.canvas

  props.fightDetections.forEach(fight => {
    const bboxA = fight.bbox_a
    const bboxB = fight.bbox_b

    drawFightPerson(ctx, canvas, bboxA, `FIGHT A:${fight.person_a_id}`, colors.fightBox, 'rgba(255, 68, 68, 0.9)')
    drawFightPerson(ctx, canvas, bboxB, `FIGHT B:${fight.person_b_id}`, colors.fightBoxAlt, 'rgba(255, 136, 0, 0.9)')

    if (bboxA && bboxA.length >= 4 && bboxB && bboxB.length >= 4) {
      const centerAx = ((bboxA[0] + bboxA[2]) / 2) * canvas.width
      const centerAy = ((bboxA[1] + bboxA[3]) / 2) * canvas.height
      const centerBx = ((bboxB[0] + bboxB[2]) / 2) * canvas.width
      const centerBy = ((bboxB[1] + bboxB[3]) / 2) * canvas.height

      ctx.beginPath()
      ctx.moveTo(centerAx, centerAy)
      ctx.lineTo(centerBx, centerBy)
      ctx.strokeStyle = colors.fightLine
      ctx.lineWidth = 2
      ctx.setLineDash([4, 4])
      ctx.stroke()
      ctx.setLineDash([])
    }

    const alertLevel = fight.alert_level || 'info'
    const levelText = alertLevel === 'critical' ? '严重斗殴!' : alertLevel === 'warning' ? '疑似斗殴' : '可疑行为'
    const levelColor = alertLevel === 'critical' ? 'rgba(255, 0, 0, 0.9)' : alertLevel === 'warning' ? 'rgba(255, 136, 0, 0.9)' : 'rgba(255, 200, 0, 0.9)'
    ctx.font = 'bold 16px sans-serif'
    const textWidth = ctx.measureText(levelText).width
    ctx.fillStyle = levelColor
    const bannerX = (canvas.width - textWidth - 20) / 2
    ctx.fillRect(bannerX, 10, textWidth + 20, 30)
    ctx.fillStyle = '#ffffff'
    ctx.textAlign = 'center'
    ctx.fillText(levelText, canvas.width / 2, 30)
  })
}

const handleClick = (event) => {
  if (!props.isDrawing) return

  const canvas = canvasRef.value
  const rect = canvas.getBoundingClientRect()
  const normX = (event.clientX - rect.left) / canvas.width
  const normY = (event.clientY - rect.top) / canvas.height
  emit('point-added', [normX, normY])
}

const handleRightClick = () => {
  if (!props.isDrawing) return
  const minPoints = props.zoneType === 'polygon' ? 3 : 2
  if (props.drawingPoints.length >= minPoints) {
    emit('zone-created', {
      points: props.drawingPoints,
      zone_type: props.zoneType
    })
  }
}

const handleMouseMove = (event) => {
  const canvas = canvasRef.value
  const rect = canvas.getBoundingClientRect()
  mousePos.value = {
    x: event.clientX - rect.left,
    y: event.clientY - rect.top
  }
  if (props.isDrawing) {
    requestAnimationFrame(drawCanvas)
  }
}

watch(() => props.frame, (newFrame) => {
  if (newFrame) {
    const img = new Image()
    img.onload = () => {
      imageRef.value = img
      drawCanvas()
    }
    img.src = `data:image/jpeg;base64,${newFrame}`
  }
})

watch(() => props.tracks, () => drawCanvas(), { deep: true })
watch(() => props.zones, () => drawCanvas(), { deep: true })
watch(() => props.drawingPoints, () => drawCanvas(), { deep: true })
watch(() => props.violatingTracks, () => drawCanvas(), { deep: true })
watch(() => props.fightDetections, () => drawCanvas(), { deep: true })

onMounted(() => {
  nextTick(() => drawCanvas())
  window.addEventListener('resize', drawCanvas)
})

onUnmounted(() => {
  window.removeEventListener('resize', drawCanvas)
})
</script>
