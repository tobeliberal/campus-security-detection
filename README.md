# 校园安防目标检测与越界预警系统

## 快速启动

### 方式一：一键安装启动（推荐）

双击运行 `install_and_run.bat`，脚本会自动完成以下操作：

1. 检查系统环境（Python、Node.js）
2. 创建Python虚拟环境
3. 安装所有Python依赖
4. 安装所有前端依赖
5. 下载YOLOv8模型文件
6. 启动后端和前端服务

### 方式二：手动安装

#### 1. 安装前置软件

| 软件 | 版本要求 | 下载地址 |
|------|----------|----------|
| Python | 3.8 - 3.11 | https://www.python.org/downloads/ |
| Node.js | 16.0+ | https://nodejs.org/ |

**注意**：安装Python时请勾选 "Add Python to PATH"

#### 2. 安装后端依赖

```bash
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

#### 3. 安装前端依赖

```bash
cd frontend
npm install --registry=https://registry.npmmirror.com
```

#### 4. 启动服务

```bash
# 启动后端（在backend目录）
.\venv\Scripts\activate
python run.py

# 启动前端（在frontend目录，新开终端）
npm run dev
```

## 访问地址

| 服务 | 地址 |
|------|------|
| 前端界面 | http://localhost:5173 |
| 后端API | http://localhost:8001 |
| API文档 | http://localhost:8001/docs |

## 功能特性

- **目标检测**：基于YOLOv8 + CBAM注意力机制的行人检测
- **目标追踪**：ByteTrack多目标追踪算法
- **越界告警**：支持多边形区域和警戒线检测
- **实时监控**：WebSocket实时视频流推送
- **IoT联动**：支持声光报警器等设备联动

## 项目结构

```
shitou/
├── backend/                 # 后端代码
│   ├── app/                 # 应用模块
│   │   ├── routes/          # API路由
│   │   ├── services/        # 业务服务
│   │   ├── models/          # 数据模型
│   │   └── tracker/         # 目标追踪
│   ├── data/                # 数据目录
│   │   └── models/          # 模型文件
│   ├── runs/                # 训练结果
│   ├── requirements.txt     # Python依赖
│   └── run.py               # 启动入口
├── frontend/                # 前端代码
│   ├── src/                 # 源代码
│   │   ├── components/      # Vue组件
│   │   ├── stores/          # 状态管理
│   │   └── views/           # 页面视图
│   ├── package.json         # Node依赖
│   └── index.html           # 入口页面
├── 核心代码/                 # 论文参考代码
├── install_and_run.bat      # 一键安装启动脚本
├── start.bat                # 快速启动脚本
└── README.md                # 说明文档
```

## 常见问题

### 1. pip安装失败

使用国内镜像源：
```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. npm安装失败

使用国内镜像源：
```bash
npm install --registry=https://registry.npmmirror.com
```

### 3. lap安装失败

需要安装Visual C++ Build Tools：
https://visualstudio.microsoft.com/visual-cpp-build-tools/

### 4. 端口被占用

修改以下文件中的端口配置：
- 后端：`backend/run.py` 中的 `port=8001`
- 前端：`frontend/vite.config.js` 中的 `server.port`

## 技术栈

- **深度学习**：PyTorch、Ultralytics YOLOv8
- **目标检测**：YOLOv8 + CBAM注意力机制
- **目标追踪**：ByteTrack
- **后端框架**：FastAPI、Uvicorn
- **前端框架**：Vue 3、Vite、TailwindCSS
- **状态管理**：Pinia

## 作者

毕业设计项目组
