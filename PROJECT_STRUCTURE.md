# 项目结构说明

## 📁 文件结构

```
.
├── app.py                      # Flask Web 服务器 - 主入口
├── index.html                  # 前端 Web 界面
├── config.py                   # 配置文件
│
├── 核心模块
│   ├── vision_engine.py        # 计算机视觉检测引擎
│   ├── ocr_engine.py           # OCR 文本提取引擎
│   ├── topology_solver.py      # 拓扑结构分析
│   ├── data_fusion.py          # 多源数据融合
│   └── llm_referee.py          # LLM Agent 核心模块 ⭐
│
├── 工具模块
│   ├── generate_high_quality_image.py   # PDF 转高质量图像
│   ├── ocr.py                           # OCR 工具
│   ├── analyze_connections.py           # 连接分析
│   ├── connection_analyzer.py           # 连接分析器
│   └── enhance_green_visibility.py      # 绿色可见性增强
│
├── 文档
│   ├── README.md               # 完整文档
│   ├── QUICK_START.md          # 快速开始
│   └── PROJECT_STRUCTURE.md    # 项目结构（本文件）
│
├── 配置文件
│   ├── requirements.txt        # Python 依赖
│   ├── .gitignore              # Git 忽略文件
│   └── start.sh                # 启动脚本
│
└── 测试
    └── test_system.py          # 系统测试脚本
```

---

## 🔧 核心模块详解

### 1. app.py - Web 服务器

**主要端点：**
- `POST /upload` - 上传 PDF 文件
- `POST /process` - CV Pipeline 处理
- `POST /process_with_llm` - LLM Agent 处理 ⭐
- `GET /results/<path>` - 获取结果文件

**处理流程：**
```
PDF上传 → 转换为图像 → 选择处理模式 → 返回结果
```

### 2. vision_engine.py - 视觉检测

**功能：**
- YOLO 目标检测（如果有模型）
- 传统 CV 方法（轮廓检测）
- 检测设备和管道

**输出：**
```python
{
    'instruments': [...],  # 检测到的仪表
    'pipelines': [...],    # 检测到的管道
    'shapes': [...]        # 其他形状
}
```

### 3. ocr_engine.py - 文本提取

**支持的 OCR 引擎：**
- EasyOCR（推荐）
- Tesseract OCR（备用）

**输出：**
```python
[
    {
        'bbox': [x1, y1, x2, y2],
        'text': '识别的文本',
        'confidence': 0.95
    },
    ...
]
```

### 4. topology_solver.py - 拓扑分析

**功能：**
- 为检测对象分配唯一 ID
- 查找附近的文本标签
- 分析设备和管道的连接关系

**输出：**
```python
{
    'instruments': [...],   # 带 ID 和标签的仪表
    'pipelines': [...],     # 带 ID 和标签的管道
    'connections': [...],   # 连接关系
    'text_regions': [...]   # 文本区域
}
```

### 5. data_fusion.py - 数据融合

**功能：**
- 融合视觉和文本信息
- 为设备添加详细标签
- 推断设备类型

**输出：**
```python
{
    'instruments': [...],   # 增强后的仪表信息
    'pipelines': [...],     # 增强后的管道信息
    'metadata': {...}       # 元数据
}
```

### 6. llm_referee.py - LLM Agent ⭐

**核心方法：**

#### `analyze_pid_pure(image_path)` - 纯视觉模式
直接将图片发送给 LLM 进行分析。

```python
result = llm_referee.analyze_pid_pure("path/to/image.png")
```

**优势：**
- 一步到位，无需预处理
- 强大的视觉理解能力
- 能理解复杂的工程图纸

**适用场景：**
- 复杂图纸
- 需要语义理解
- 快速原型

#### `analyze_pid_enhanced(image_path, vision_results, ocr_results)` - 增强模式
先用 CV + OCR 提取信息，然后让 LLM 综合分析。

```python
vision_results = vision_engine.process(image_path)
ocr_results = ocr_engine.extract_text(image_path)
result = llm_referee.analyze_pid_enhanced(image_path, vision_results, ocr_results)
```

**优势：**
- 结合 CV 的精确性和 LLM 的理解能力
- LLM 可以修正 CV 的错误
- 获得最佳效果

**适用场景：**
- 高精度需求
- 复杂工程图纸
- 关键项目

---

## 🔄 处理流程对比

### CV Pipeline 流程

```
PDF上传
  ↓
转换为图像
  ↓
Vision Engine (检测设备和管道)
  ↓
OCR Engine (提取文本)
  ↓
Topology Solver (分析拓扑)
  ↓
Data Fusion (融合数据)
  ↓
返回结果
```

**优点：** 快速、本地处理、无成本
**缺点：** 准确度受限于 CV 算法

### Pure LLM 流程

```
PDF上传
  ↓
转换为图像
  ↓
LLM Referee (直接分析图片)
  ↓
返回结果
```

**优点：** 智能、理解能力强、简单
**缺点：** 需要 API 调用、成本较高

### Enhanced LLM 流程

```
PDF上传
  ↓
转换为图像
  ↓
并行执行：
  - Vision Engine (检测)
  - OCR Engine (文本提取)
  ↓
LLM Referee (综合分析)
  ↓
返回结果
```

**优点：** 最高准确度、结合两者优势
**缺点：** 处理时间长、成本最高

---

## 🎨 前端界面

### index.html - Web 界面

**主要组件：**
1. **上传区域** - 支持拖拽上传
2. **模式选择** - 三种处理模式
3. **控制面板** - 处理和下载按钮
4. **结果展示** - 三个标签页：
   - Detected Entities - 检测实体列表
   - LLM Analysis - LLM 分析结果
   - Raw JSON - 原始 JSON 数据

**技术栈：**
- 原生 JavaScript（无框架）
- 现代 CSS（渐变、阴影、动画）
- 响应式设计

---

## 📊 数据流

### 完整数据流（Enhanced LLM）

```
1. 用户上传 PDF
   └─> Flask 接收
       └─> 保存到 results/{task_id}/

2. PDF 转图像
   └─> generate_high_quality_pdf_image()
       └─> results/{task_id}/pid_original.png

3. Vision 检测
   └─> vision_engine.process()
       └─> {instruments: [...], pipelines: [...]}

4. OCR 提取
   └─> ocr_engine.extract_text()
       └─> [{bbox, text, confidence}, ...]

5. Topology 分析
   └─> topology_solver.build_topology()
       └─> {instruments: [...], connections: [...]}

6. Data Fusion
   └─> data_fusion.fuse()
       └─> {增强的实体信息}

7. LLM 分析
   └─> llm_referee.analyze_pid_enhanced()
       └─> {完整的分析结果}

8. 返回前端
   └─> {entities: [...], llm_analysis: "..."}
```

---

## 🔐 配置管理

### config.py - 集中配置

```python
# API 配置
API_CONFIG = {
    "api_key": "your-key",
    "base_url": "https://api.openai.com/v1",
    "model": "gpt-4o"
}

# 文件上传配置
UPLOAD_CONFIG = {
    "max_file_size": 64 * 1024 * 1024,
    "allowed_extensions": [".pdf"]
}

# 图像处理配置
IMAGE_CONFIG = {
    "pdf_resolution": 300,
    "enhance": True
}

# 模型配置
MODEL_CONFIG = {
    "yolo_model_path": None,
    "use_gpu": False
}
```

---

## 🧪 测试

### test_system.py - 系统测试

**测试项目：**
1. 依赖检查（Flask, OpenCV, NumPy, OpenAI 等）
2. 模块导入测试
3. 模块初始化测试

**运行：**
```bash
python test_system.py
```

---

## 📝 扩展开发

### 添加新的检测算法

1. 在 `vision_engine.py` 中添加新方法
2. 更新 `process()` 方法以支持新算法

### 添加新的 OCR 引擎

1. 在 `ocr_engine.py` 中添加新引擎
2. 更新 `extract_text()` 方法

### 添加新的处理端点

1. 在 `app.py` 中添加新的 `@app.route()`
2. 实现处理逻辑
3. 在 `index.html` 中添加对应的 UI

---

## 📚 依赖说明

### 必需依赖
- **flask** - Web 框架
- **opencv-python** - 计算机视觉
- **numpy** - 数值计算
- **pillow** - 图像处理
- **openai** - LLM API
- **pdfplumber** - PDF 处理

### 可选依赖
- **easyocr** - OCR（推荐）
- **pytesseract** - OCR（备用）
- **ultralytics** - YOLO 模型

---

## 🚀 性能优化建议

1. **批量处理** - 使用 CV Pipeline
2. **GPU 加速** - 启用 `use_gpu=True`
3. **缓存结果** - 避免重复处理
4. **并行处理** - 使用多进程
5. **模型优化** - 使用量化的 YOLO 模型

---

**更新日期：** 2025-12-08  
**版本：** 1.0.0
