# P&ID 识图系统 - 双模式版本

欢迎使用 P&ID（管道和仪表图）智能识图系统！

## 🎯 你有两种使用方式

本项目提供**两个完整的系统**，满足不同需求：

### 🤖 模式 A：对话式 AI Agent（**推荐新手**）

像和 ChatGPT 对话一样使用 P&ID 分析！

```bash
bash start_chat.sh
```

**特点**：
- 💬 自然语言对话
- 🧠 AI 自动选择工具
- 🔄 多轮深度交互
- 📚 记住对话历史

**适合**：所有用户，尤其是新手和需要交互式分析的场景

**详细文档** → [README_CHAT.md](README_CHAT.md)

---

### 🖥️ 模式 B：传统按钮式（**推荐专家**）

经典的 Web 应用，明确控制每个步骤

```bash
bash start.sh
```

**特点**：
- 🔘 三个按钮明确选择
- ⚡ 直接快速执行
- 📊 结构化数据输出
- 🎯 精确控制流程

**适合**：专业用户和批量处理场景

**详细文档** → [README.md](README.md)

---

## 📖 快速选择指南

**我应该用哪个？** → 查看 [CHOOSE_YOUR_MODE.md](CHOOSE_YOUR_MODE.md)

**两者有什么区别？** → 查看 [COMPARISON.md](COMPARISON.md)

**完整实现说明** → 查看 [FINAL_SUMMARY.md](FINAL_SUMMARY.md)

---

## 🚀 5 秒开始

### 推荐路径（对话式 Agent）

```bash
# 1. 安装依赖（首次）
pip install -r requirements.txt

# 2. 配置 API Key（编辑 app_chat.py 第 25 行）

# 3. 启动
bash start_chat.sh

# 4. 访问
http://localhost:5000

# 5. 上传图片，开始对话！
```

---

## 💡 核心功能

两个系统都支持三种 P&ID 分析方法：

### 1. 🖥️ CV Pipeline（快速）
- 计算机视觉检测
- OCR 文本提取
- 拓扑结构分析
- **适合**：标准图纸，快速处理

### 2. 🤖 Pure LLM Vision（智能）
- 多模态 LLM 直接理解图片
- 强大的语义分析
- **适合**：复杂图纸，深度理解

### 3. ⚡ Enhanced Mode（精确）
- CV + LLM 综合分析
- 验证和修正结果
- **适合**：关键项目，最高精度

---

## 📊 对比一览

| 特性 | Agent 模式 | 传统模式 |
|------|-----------|---------|
| 交互方式 | 💬 对话 | 🖱️ 点击 |
| 易用性 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| 学习曲线 | 5分钟 | 30分钟 |
| AI 决策 | ✅ | ❌ |
| 批量处理 | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| 深度交互 | ⭐⭐⭐⭐⭐ | ⭐ |

详细对比 → [COMPARISON.md](COMPARISON.md)

---

## 📁 项目结构

### 对话式 Agent 核心文件
```
pid_agent.py         # 🧠 Agent 核心（Function Calling）
app_chat.py          # 🌐 Flask 后端（对话 API）
index_chat.html      # 💬 聊天界面
start_chat.sh        # 🚀 启动脚本
README_CHAT.md       # 📖 使用文档
```

### 传统系统核心文件
```
app.py               # 🌐 Flask 后端（传统 API）
index.html           # 🖥️ 传统界面
start.sh             # 🚀 启动脚本
README.md            # 📖 使用文档
```

### 共享引擎
```
vision_engine.py     # 计算机视觉引擎
ocr_engine.py        # OCR 引擎
topology_solver.py   # 拓扑分析器
data_fusion.py       # 数据融合器
llm_referee.py       # LLM 工具
```

---

## 🎬 使用示例

### Agent 模式示例

```
用户: [上传 P&ID 图] 请分析这张图

AI Agent: 我看到这是一张复杂的化工流程图，
         我会使用增强模式进行深度分析。
         
         🔧 正在使用 Enhanced Mode...
         
         分析完成！这张图展示了精馏分离系统：
         - 主要设备：精馏塔 C-101、换热器 E-101...
         - 控制回路：温度控制 TIC-101、压力控制 PIC-102...
         - 工艺流程：原料从 V-101 进入...

用户: E-101 的设计参数是多少？

AI Agent: 根据图上标注，E-101 换热器的参数为：
         - 设计温度：120°C
         - 设计压力：1.6 MPa
         - 换热面积：25 m²

用户: 还有其他换热器吗？

AI Agent: 是的，系统中还有两个换热器：
         - E-102：冷凝器，位于塔顶
         - E-103：再沸器，位于塔底
         ...
```

### 传统模式示例

```
1. 上传 PDF 文件
2. 选择处理模式：
   [ CV Pipeline ] [ Pure LLM ] [ Enhanced LLM ]
3. 点击 "开始处理"
4. 查看结果：
   - 检测到的实体列表
   - 结构化 JSON 数据
   - 可视化标注
```

---

## 🔧 配置

### API Key 配置

**Agent 模式**：编辑 `app_chat.py` 第 25-28 行
```python
agent = PIDAgent(
    api_key="your-api-key-here",
    base_url="https://api.openai.com/v1"
)
```

**传统模式**：编辑 `app.py` 第 36-39 行
```python
llm_referee = LLMReferee(
    api_key="your-api-key-here",
    base_url="https://api.openai.com/v1"
)
```

### 环境要求

- Python 3.8+
- OpenAI API Key（支持 GPT-4o）
- 依赖包：见 `requirements.txt`

---

## 📚 文档导航

### 新手必读
1. [CHOOSE_YOUR_MODE.md](CHOOSE_YOUR_MODE.md) - 选择使用哪个模式
2. [README_CHAT.md](README_CHAT.md) - Agent 模式完整指南
3. [QUICK_START.md](QUICK_START.md) - 传统模式快速开始

### 深入了解
- [COMPARISON.md](COMPARISON.md) - 两种模式详细对比
- [FINAL_SUMMARY.md](FINAL_SUMMARY.md) - 完整实现总结
- [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) - 项目结构说明

### 部署运维
- [DEPLOYMENT_CHECKLIST.md](DEPLOYMENT_CHECKLIST.md) - 部署检查清单
- [test_system.py](test_system.py) - 系统测试脚本

### 代码示例
- [demo_usage.py](demo_usage.py) - Agent 使用示例

---

## 🌟 核心亮点

### Agent 模式的创新
- **Function Calling**：LLM 作为大脑，智能调度工具
- **对话式交互**：自然语言，无需学习
- **上下文记忆**：多轮对话，深度分析
- **智能决策**：AI 自动选择最优方法

### 传统模式的优势
- **明确控制**：用户完全掌控流程
- **批量处理**：适合重复性任务
- **性能可预测**：每个工具特点清晰

---

## 🚀 开始使用

### 我的建议

1. **先试试 Agent 模式**（5分钟）
   ```bash
   bash start_chat.sh
   ```
   - 体验现代 AI 交互
   - 上传图片，随便聊聊
   
2. **再看看传统模式**（10分钟）
   ```bash
   bash start.sh
   ```
   - 了解每个工具的特点
   - 看看结构化输出

3. **根据需求选择**
   - 日常分析 → Agent 模式
   - 批量处理 → 传统模式

---

## 🎉 立即开始

```bash
# 推荐：对话式 Agent
bash start_chat.sh

# 访问
http://localhost:5000

# 开始你的 P&ID 分析之旅！
```

---

## 📞 帮助

- 遇到问题？查看 [DEPLOYMENT_CHECKLIST.md](DEPLOYMENT_CHECKLIST.md)
- 想了解实现？查看 [FINAL_SUMMARY.md](FINAL_SUMMARY.md)
- 不知道选哪个？查看 [CHOOSE_YOUR_MODE.md](CHOOSE_YOUR_MODE.md)

---

**Enjoy! 🎊**

---

**更新日期**：2025-12-08  
**版本**：2.0（双模式）  
**许可证**：MIT
