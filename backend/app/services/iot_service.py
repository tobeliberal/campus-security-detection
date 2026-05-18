import json
import asyncio
from datetime import datetime
from typing import Optional, Dict, List
import httpx

from ..config import settings


class IoTService:
    """
    IoT联动服务
    
    当检测到越界违规时，触发IoT设备联动（声光报警器等）
    """
    
    def __init__(self, enabled: bool = True, webhook_url: Optional[str] = None):
        self.enabled = enabled or settings.IoT_ENABLED
        self.webhook_url = webhook_url or settings.IoT_WEBHOOK_URL
        
        self.device_status: Dict[str, Dict] = {
            'alarm_light': {
                'device_id': 'alarm_light_001',
                'device_name': '声光报警器',
                'status': 'offline',
                'last_triggered': None
            },
            'speaker': {
                'device_id': 'speaker_001',
                'device_name': '广播音箱',
                'status': 'offline',
                'last_triggered': None
            },
            'camera': {
                'device_id': 'camera_001',
                'device_name': '监控摄像头',
                'status': 'online',
                'last_triggered': None
            }
        }
        
        self.command_history: List[Dict] = []
        self.max_history = 100
    
    async def trigger_alarm(self, alert: Dict) -> Dict:
        """
        触发报警联动
        
        Args:
            alert: 告警信息
            
        Returns:
            联动执行结果
        """
        if not self.enabled:
            return {'success': False, 'message': 'IoT service is disabled'}
        
        commands = self._generate_commands(alert)
        
        results = []
        for command in commands:
            result = await self._execute_command(command)
            results.append(result)
            
            self.command_history.append({
                'timestamp': datetime.now().isoformat(),
                'command': command,
                'result': result
            })
        
        if len(self.command_history) > self.max_history:
            self.command_history = self.command_history[-self.max_history:]
        
        return {
            'success': all(r.get('success', False) for r in results),
            'commands': commands,
            'results': results
        }
    
    def _generate_commands(self, alert: Dict) -> List[Dict]:
        """
        生成IoT控制指令
        
        Args:
            alert: 告警信息
            
        Returns:
            控制指令列表
        """
        alert_level = alert.get('alert_level', 'warning')
        zone_name = alert.get('zone_name', '未知区域')
        track_id = alert.get('track_id', '?')
        
        duration_map = {
            'critical': 30,
            'warning': 15,
            'info': 5
        }
        duration = duration_map.get(alert_level, 10)
        
        commands = [
            {
                'device_id': 'alarm_light_001',
                'device_type': 'alarm_light',
                'action': 'trigger',
                'parameters': {
                    'mode': 'flash',
                    'color': 'red' if alert_level == 'critical' else 'yellow',
                    'duration': duration,
                    'pattern': 'rapid' if alert_level == 'critical' else 'normal'
                },
                'metadata': {
                    'alert_id': alert.get('alert_id'),
                    'zone_name': zone_name,
                    'track_id': track_id,
                    'timestamp': datetime.now().isoformat()
                }
            },
            {
                'device_id': 'speaker_001',
                'device_type': 'speaker',
                'action': 'play',
                'parameters': {
                    'type': 'alert',
                    'volume': 80 if alert_level == 'critical' else 60,
                    'message': f'警告！{zone_name}检测到人员越界，请立即离开！',
                    'repeat': 3 if alert_level == 'critical' else 1
                },
                'metadata': {
                    'alert_id': alert.get('alert_id'),
                    'zone_name': zone_name,
                    'track_id': track_id,
                    'timestamp': datetime.now().isoformat()
                }
            }
        ]
        
        return commands
    
    async def _execute_command(self, command: Dict) -> Dict:
        """
        执行IoT控制指令
        
        Args:
            command: 控制指令
            
        Returns:
            执行结果
        """
        device_id = command.get('device_id')
        device_type = command.get('device_type')
        action = command.get('action')
        
        print(f"[IoT] Executing command: {json.dumps(command, ensure_ascii=False, indent=2)}")
        
        if self.webhook_url:
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.post(
                        self.webhook_url,
                        json=command,
                        timeout=5.0
                    )
                    
                    if response.status_code == 200:
                        return {
                            'success': True,
                            'device_id': device_id,
                            'action': action,
                            'response': response.json()
                        }
                    else:
                        return {
                            'success': False,
                            'device_id': device_id,
                            'action': action,
                            'error': f'HTTP {response.status_code}'
                        }
                        
            except Exception as e:
                return {
                    'success': False,
                    'device_id': device_id,
                    'action': action,
                    'error': str(e)
                }
        else:
            if device_type in self.device_status:
                self.device_status[device_type]['status'] = 'active'
                self.device_status[device_type]['last_triggered'] = datetime.now().isoformat()
            
            return {
                'success': True,
                'device_id': device_id,
                'action': action,
                'message': 'Command simulated successfully',
                'simulated': True
            }
    
    async def stop_alarm(self, device_id: Optional[str] = None) -> Dict:
        """
        停止报警
        
        Args:
            device_id: 指定设备ID，为None时停止所有设备
            
        Returns:
            执行结果
        """
        commands = []
        
        if device_id:
            commands.append({
                'device_id': device_id,
                'action': 'stop',
                'parameters': {}
            })
        else:
            for device_type, device_info in self.device_status.items():
                commands.append({
                    'device_id': device_info['device_id'],
                    'action': 'stop',
                    'parameters': {}
                })
        
        results = []
        for command in commands:
            result = await self._execute_command(command)
            results.append(result)
        
        return {
            'success': True,
            'commands': commands,
            'results': results
        }
    
    def get_device_status(self) -> Dict[str, Dict]:
        """获取所有设备状态"""
        return self.device_status
    
    def get_command_history(self, limit: int = 20) -> List[Dict]:
        """获取指令历史"""
        return self.command_history[-limit:]
    
    def update_device_status(self, device_type: str, status: str):
        """更新设备状态"""
        if device_type in self.device_status:
            self.device_status[device_type]['status'] = status
    
    def enable(self):
        """启用IoT服务"""
        self.enabled = True
    
    def disable(self):
        """禁用IoT服务"""
        self.enabled = False
