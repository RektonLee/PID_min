# P&ID 识图系统 - LLM Agent 增强版

一个智能的 P&ID（管道和仪表图）识别系统，集成了传统计算机视觉和先进的 LLM Agent 功能。

## 🌟 核心功能

### 三种处理模式

1. **🖥️ CV Pipeline Mode（传统视觉流程）**
   - 计算机视觉检测设备和管道
   - OCR 文本提取
   - 拓扑结构分析
   - 数据融合
   - 适用于需要结构化数据和高性能的场景

2. **🤖 Pure LLM Mode（纯 LLM 模式）**
   - 直接将 P&ID 图片发送给多模态 LLM
   - 利用 LLM 的视觉理解能力直接分析
   - 无需预处理，一步到位
   - 适用于复杂图纸和需要语义理解的场景

3. **⚡ Enhanced LLM Mode（增强 LLM 模式）**
   - 先使用 CV + OCR 提取初步信息
   - 将检测结果和图片一起发送给 LLM
   - LLM 基于多模态信息进行综合分析和修正
   - 结合了两种方法的优势，获得最佳效果

## 🚀 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置 API Key

在 `app.py` 中配置你的 OpenAI API Key：

```python
llm_referee = LLMReferee(
    api_key="your-api-key-here",
    base_url="https://api.openai.com/v1"  # 或其他兼容的 API 端点
)
```

### 运行服务

```bash
python app.py
```

服务将在 `http://localhost:5000` 启动。

## 📖 使用说明

### Web 界面使用

1. **上传 PDF**
   - 点击或拖拽上传 P&ID PDF 文件
   - 系统会自动转换为高质量图片

2. **选择处理模式**
   - CV Pipeline：传统视觉流程，快速准确
   - Pure LLM：纯视觉 Agent，理解能力强
   - Enhanced LLM：增强模式，综合两者优势

3. **开始处理**
   - 点击对应按钮开始处理
   - 等待处理完成

4. **查看结果**
   - Detected Entities：检测到的设备和管道列表
   - LLM Analysis：LLM 的专业分析（LLM 模式）
   - Raw JSON：完整的 JSON 结果数据

### API 使用

#### 上传 PDF

```bash
curl -X POST http://localhost:5000/upload \
  -F "file=@your_pid.pdf"
```

返回：
```json
{
  "task_id": "pid_diagram_20231208_123456",
  "image_url": "/results/pid_diagram_20231208_123456/pid_original.png",
  "image_width": 2000,
  "image_height": 1500
}
```

#### CV Pipeline 处理

```bash
curl -X POST http://localhost:5000/process \
  -H "Content-Type: application/json" \
  -d '{"task_id": "pid_diagram_20231208_123456"}'
```

#### LLM Agent 处理

```bash
# Pure LLM Mode
curl -X POST http://localhost:5000/process_with_llm \
  -H "Content-Type: application/json" \
  -d '{"task_id": "pid_diagram_20231208_123456", "mode": "pure"}'

# Enhanced LLM Mode
curl -X POST http://localhost:5000/process_with_llm \
  -H "Content-Type: application/json" \
  -d '{"task_id": "pid_diagram_20231208_123456", "mode": "enhanced"}'
```

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                     Flask Web Server                     │
└─────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
        ▼                   ▼                   ▼
   [CV Pipeline]    [Pure LLM Mode]    [Enhanced LLM Mode]
        │                   │                   │
        ├─> Vision Engine   └─> LLM Referee    ├─> Vision Engine
        ├─> OCR Engine                          ├─> OCR Engine
        ├─> Topology Solver                     └─> LLM Referee
        ├─> Data Fusion                              (with context)
        └─> LLM Referee
             (optional)
```

## 📦 模块说明

- **vision_engine.py**: 计算机视觉检测引擎，支持 YOLO 和传统 CV 方法
- **ocr_engine.py**: OCR 文本提取引擎，支持 EasyOCR 和 Tesseract
- **topology_solver.py**: 拓扑结构分析，建立设备和管道的连接关系
- **data_fusion.py**: 多源数据融合，整合视觉和文本信息
- **llm_referee.py**: LLM Agent 核心模块
  - `adjudicate()`: 审核和修正 CV 流程结果
  - `analyze_pid_pure()`: 纯视觉 LLM 分析
  - `analyze_pid_enhanced()`: 增强型 LLM 分析
- **app.py**: Flask Web 服务器和 API
- **index.html**: 现代化的 Web 前端界面

## 🔧 高级配置

### YOLO 模型配置

如果你有训练好的 P&ID YOLO 模型：

```python
vision_engine = VisionEngine(yolov8_model_path="path/to/your/model.pt")
```

### GPU 加速

启用 GPU 加速 OCR：

```python
ocr_engine = OCREngine(use_gpu=True)
```

### LLM 模型选择

在 `llm_referee.py` 中修改模型：

```python
self.model = "gpt-4o"  # 或 "gpt-4-vision-preview", "claude-3-opus" 等
```

## 📊 结果格式

### 标准输出格式

```json
{
  "instruments": [
    {
      "id": "inst_1",
      "label": "PI-101",
      "type": "pressure_indicator",
      "bbox": [100, 200, 150, 250],
      "description": "Pressure indicator for main pipeline",
      "connections": ["pipe_1"]
    }
  ],
  "pipelines": [
    {
      "id": "pipe_1",
      "label": "Main Process Line",
      "type": "main_pipe",
      "bbox": [50, 220, 500, 240],
      "connected_instruments": ["inst_1", "inst_2"]
    }
  ],
  "metadata": {
    "image_size": [1500, 2000],
    "total_instruments": 5,
    "total_pipelines": 3
  }
}
```

## 🎯 最佳实践

### 选择处理模式的建议

- **简单图纸、需要快速处理** → CV Pipeline Mode
- **复杂图纸、需要语义理解** → Pure LLM Mode  
- **要求最高准确度** → Enhanced LLM Mode

### 性能优化

1. 对于批量处理，优先使用 CV Pipeline
2. LLM 模式适合单张高价值图纸的深度分析
3. Enhanced 模式虽然慢，但能获得最好的结果

### 成本考虑

- CV Pipeline：只使用本地计算，成本低
- Pure LLM：每次调用需要发送完整图片，成本中等
- Enhanced LLM：需要两次处理，成本较高但效果最好

## 📝 许可证

MIT License

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系方式

如有问题请提交 Issue。
