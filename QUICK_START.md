# 快速开始指南

## 5 分钟上手 P&ID 识图系统

### 1️⃣ 安装依赖

```bash
pip install -r requirements.txt
```

### 2️⃣ 配置 API Key

编辑 `app.py` 第 36-39 行，配置你的 OpenAI API Key：

```python
llm_referee = LLMReferee(
    api_key="your-api-key-here",  # 👈 替换为你的 API Key
    base_url="https://api.openai.com/v1"  # 或其他兼容端点
)
```

💡 也可以在 `config.py` 中配置。

### 3️⃣ 启动服务

**方式一：使用启动脚本**
```bash
bash start.sh
```

**方式二：直接运行**
```bash
python app.py
```

### 4️⃣ 打开网页

在浏览器中访问：`http://localhost:5000`

### 5️⃣ 使用系统

1. **上传 PDF**：拖拽或点击上传 P&ID PDF 文件
2. **选择模式**：
   - 🖥️ **CV Pipeline**：快速，适合标准图纸
   - 🤖 **Pure LLM**：智能，适合复杂图纸  
   - ⚡ **Enhanced LLM**：精准，综合两者优势
3. **开始处理**：点击按钮，等待结果
4. **查看结果**：查看检测到的设备、管道和 LLM 分析

---

## 三种模式对比

| 特性 | CV Pipeline | Pure LLM | Enhanced LLM |
|------|-------------|----------|--------------|
| **速度** | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ |
| **准确度** | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **成本** | 免费 | 中等 | 较高 |
| **理解能力** | ⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **适用场景** | 批量处理 | 复杂图纸 | 高精度需求 |

---

## 常见问题

### Q1: 提示缺少依赖？
```bash
# 安装基础依赖
pip install flask opencv-python numpy pillow openai pdfplumber

# 安装可选依赖（OCR）
pip install easyocr pytesseract

# 安装可选依赖（YOLO）
pip install ultralytics
```

### Q2: API Key 错误？
确保你的 API Key 有效，并且支持视觉模型（如 `gpt-4o`）。

### Q3: PDF 转换失败？
检查 `pdfplumber` 是否正确安装：
```bash
pip install --upgrade pdfplumber
```

### Q4: 想使用自己的 YOLO 模型？
在 `app.py` 第 30 行配置：
```python
vision_engine = VisionEngine(yolov8_model_path="path/to/your/model.pt")
```

---

## 测试系统

运行测试脚本检查系统状态：

```bash
python test_system.py
```

输出示例：
```
🧪 P&ID Recognition System - Component Test
============================================================
📦 Testing dependencies...
✅ Flask installed
✅ OpenCV installed
✅ NumPy installed
...
✅ All tests passed! System is ready.
```

---

## API 使用示例

### Python 示例

```python
import requests

# 1. 上传 PDF
with open('your_pid.pdf', 'rb') as f:
    response = requests.post('http://localhost:5000/upload', files={'file': f})
    task_id = response.json()['task_id']

# 2. 使用 Pure LLM 模式处理
response = requests.post('http://localhost:5000/process_with_llm', 
    json={'task_id': task_id, 'mode': 'pure'})
result = response.json()

print(f"检测到 {len(result['entities'])} 个实体")
print(f"LLM 分析: {result['llm_analysis']}")
```

### cURL 示例

```bash
# 1. 上传 PDF
curl -X POST http://localhost:5000/upload \
  -F "file=@your_pid.pdf" \
  > upload_result.json

# 2. 提取 task_id
TASK_ID=$(cat upload_result.json | jq -r '.task_id')

# 3. 处理（Enhanced LLM 模式）
curl -X POST http://localhost:5000/process_with_llm \
  -H "Content-Type: application/json" \
  -d "{\"task_id\": \"$TASK_ID\", \"mode\": \"enhanced\"}" \
  > result.json

# 4. 查看结果
cat result.json | jq '.entities[] | .name'
```

---

## 下一步

- 📖 查看 [README.md](README.md) 了解详细信息
- 🔧 编辑 [config.py](config.py) 自定义配置
- 🧪 运行 [test_system.py](test_system.py) 测试系统
- 💻 查看 [app.py](app.py) 了解 API 细节

---

**🎉 祝使用愉快！**
