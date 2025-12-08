# 🚀 部署检查清单

## 部署前检查

### ✅ 1. 环境准备

- [ ] Python 3.8+ 已安装
  ```bash
  python --version  # 应该 >= 3.8
  ```

- [ ] pip 已更新
  ```bash
  pip install --upgrade pip
  ```

- [ ] 系统依赖（Linux）
  ```bash
  # Ubuntu/Debian
  sudo apt-get install -y tesseract-ocr
  
  # CentOS/RHEL
  sudo yum install -y tesseract
  ```

### ✅ 2. Python 依赖安装

- [ ] 安装所有依赖
  ```bash
  pip install -r requirements.txt
  ```

- [ ] 验证关键依赖
  ```bash
  python -c "import flask; print('Flask OK')"
  python -c "import cv2; print('OpenCV OK')"
  python -c "import openai; print('OpenAI OK')"
  ```

### ✅ 3. 配置文件

- [ ] **必需：配置 API Key**
  
  方式一：编辑 `app.py` (第 36-39 行)
  ```python
  llm_referee = LLMReferee(
      api_key="your-actual-api-key-here",
      base_url="https://api.openai.com/v1"
  )
  ```
  
  方式二：编辑 `config.py`
  ```python
  API_CONFIG = {
      "api_key": "your-actual-api-key-here",
      "base_url": "https://api.openai.com/v1",
      ...
  }
  ```
  
  方式三：使用环境变量
  ```bash
  export OPENAI_API_KEY="your-actual-api-key-here"
  ```

- [ ] 验证 API Key 有效性
  ```bash
  curl https://api.openai.com/v1/models \
    -H "Authorization: Bearer your-actual-api-key-here"
  ```

### ✅ 4. 目录结构

- [ ] 创建必要的目录
  ```bash
  mkdir -p uploads
  mkdir -p results
  ```

- [ ] 检查权限
  ```bash
  chmod 755 uploads
  chmod 755 results
  chmod +x start.sh
  ```

### ✅ 5. 运行测试

- [ ] 运行系统测试
  ```bash
  python test_system.py
  ```
  
  期望输出：
  ```
  ✅ All tests passed! System is ready.
  ```

### ✅ 6. 防火墙配置

- [ ] 开放端口 5000
  ```bash
  # Ubuntu/Debian (UFW)
  sudo ufw allow 5000/tcp
  
  # CentOS/RHEL (firewalld)
  sudo firewall-cmd --permanent --add-port=5000/tcp
  sudo firewall-cmd --reload
  ```

---

## 启动应用

### 方式一：使用启动脚本（推荐）

```bash
bash start.sh
```

### 方式二：直接运行

```bash
python app.py
```

### 方式三：使用 Gunicorn（生产环境）

```bash
# 安装 Gunicorn
pip install gunicorn

# 启动
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### 方式四：使用 Docker（推荐生产环境）

创建 `Dockerfile`:
```dockerfile
FROM python:3.9-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p uploads results

EXPOSE 5000

CMD ["python", "app.py"]
```

构建和运行：
```bash
docker build -t pid-recognition .
docker run -p 5000:5000 -e OPENAI_API_KEY=your-key pid-recognition
```

---

## 验证部署

### ✅ 1. 健康检查

- [ ] 访问首页
  ```bash
  curl http://localhost:5000
  # 应该返回 HTML 内容
  ```

- [ ] 在浏览器打开
  ```
  http://localhost:5000
  # 应该看到漂亮的渐变紫色界面
  ```

### ✅ 2. 功能测试

#### 测试 1：上传 PDF
```bash
# 准备测试 PDF
curl -X POST http://localhost:5000/upload \
  -F "file=@test.pdf"
```

期望返回：
```json
{
  "task_id": "test_20231208_123456",
  "image_url": "/results/test_20231208_123456/pid_original.png",
  "image_width": 2000,
  "image_height": 1500
}
```

#### 测试 2：CV Pipeline 处理
```bash
curl -X POST http://localhost:5000/process \
  -H "Content-Type: application/json" \
  -d '{"task_id": "test_20231208_123456"}'
```

#### 测试 3：Pure LLM 处理
```bash
curl -X POST http://localhost:5000/process_with_llm \
  -H "Content-Type: application/json" \
  -d '{"task_id": "test_20231208_123456", "mode": "pure"}'
```

#### 测试 4：Enhanced LLM 处理
```bash
curl -X POST http://localhost:5000/process_with_llm \
  -H "Content-Type: application/json" \
  -d '{"task_id": "test_20231208_123456", "mode": "enhanced"}'
```

### ✅ 3. 性能检查

- [ ] CPU 使用率正常（< 80%）
- [ ] 内存使用正常（< 2GB）
- [ ] 响应时间正常
  - 上传：< 5 秒
  - CV Pipeline：< 15 秒
  - LLM 处理：< 60 秒

---

## 生产环境部署

### ✅ 1. 安全配置

- [ ] **不要**在代码中硬编码 API Key
- [ ] 使用环境变量或密钥管理服务
- [ ] 启用 HTTPS
- [ ] 添加认证（如 JWT）
- [ ] 限制上传文件大小
- [ ] 添加速率限制

### ✅ 2. 性能优化

- [ ] 使用 Redis 缓存结果
- [ ] 配置 Nginx 反向代理
- [ ] 启用 GZIP 压缩
- [ ] 使用 CDN 服务静态文件
- [ ] 配置日志轮转

示例 Nginx 配置：
```nginx
server {
    listen 80;
    server_name your-domain.com;

    client_max_body_size 64M;

    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_read_timeout 300s;
    }

    location /results/ {
        alias /path/to/workspace/results/;
        expires 1d;
    }
}
```

### ✅ 3. 监控和日志

- [ ] 配置应用日志
  ```python
  import logging
  logging.basicConfig(
      level=logging.INFO,
      format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
      handlers=[
          logging.FileHandler('app.log'),
          logging.StreamHandler()
      ]
  )
  ```

- [ ] 设置错误监控（如 Sentry）
- [ ] 配置性能监控（如 New Relic）
- [ ] 设置磁盘空间告警

### ✅ 4. 备份和恢复

- [ ] 定期备份 results 目录
- [ ] 配置数据库（如需要）
- [ ] 文档版本控制
- [ ] 测试恢复流程

---

## 常见问题排查

### ❌ 问题 1：模块导入失败

**症状：**
```
ModuleNotFoundError: No module named 'xxx'
```

**解决：**
```bash
pip install -r requirements.txt
# 或单独安装
pip install xxx
```

### ❌ 问题 2：API Key 无效

**症状：**
```
openai.error.AuthenticationError: Invalid API key
```

**解决：**
1. 检查 API Key 是否正确
2. 确认 API Key 有访问权限
3. 检查 base_url 是否正确

### ❌ 问题 3：PDF 转换失败

**症状：**
```
Error: PDF file not found or cannot be converted
```

**解决：**
```bash
# 安装 pdfplumber
pip install --upgrade pdfplumber

# 检查 PDF 文件是否损坏
pdfinfo test.pdf
```

### ❌ 问题 4：OCR 识别失败

**症状：**
```
Warning: EasyOCR not available
```

**解决：**
```bash
# 安装 EasyOCR
pip install easyocr

# 或使用 Tesseract 备用
sudo apt-get install tesseract-ocr
pip install pytesseract
```

### ❌ 问题 5：内存不足

**症状：**
```
MemoryError: Cannot allocate memory
```

**解决：**
1. 降低 PDF 分辨率（300 DPI → 150 DPI）
2. 关闭 GPU 加速
3. 增加 swap 空间
4. 使用更小的 LLM 模型

### ❌ 问题 6：端口被占用

**症状：**
```
OSError: [Errno 48] Address already in use
```

**解决：**
```bash
# 查找占用端口的进程
lsof -i :5000

# 杀死进程
kill -9 <PID>

# 或使用其他端口
python app.py --port 5001
```

---

## 维护清单

### 📅 每日

- [ ] 检查错误日志
- [ ] 监控 API 使用量
- [ ] 检查磁盘空间

### 📅 每周

- [ ] 清理临时文件
- [ ] 备份重要结果
- [ ] 检查系统更新

### 📅 每月

- [ ] 更新依赖包
- [ ] 审查性能指标
- [ ] 优化数据库（如有）

---

## 部署完成 ✅

恭喜！系统已成功部署。

**下一步：**
1. 📚 阅读 [README.md](README.md) 了解详细功能
2. 🚀 尝试上传第一个 P&ID 图纸
3. 📊 监控系统运行状态
4. 💬 收集用户反馈
5. 🔧 根据需求调整配置

**支持：**
- 📖 文档：查看项目中的 MD 文件
- 🐛 问题：提交 GitHub Issue
- 💡 建议：欢迎提出改进意见

---

**部署日期：** _____________  
**部署人员：** _____________  
**环境：** □ 开发 □ 测试 □ 生产  
**状态：** □ 成功 □ 失败 □ 部分成功
