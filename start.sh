#!/bin/bash

echo "🚀 Starting P&ID Recognition System with LLM Agent..."
echo ""

# 检查依赖
echo "📦 Checking dependencies..."
if ! python -c "import flask" 2>/dev/null; then
    echo "❌ Flask not found. Installing dependencies..."
    pip install -r requirements.txt
fi

# 创建必要的目录
echo "📁 Creating necessary directories..."
mkdir -p uploads
mkdir -p results

# 启动服务
echo ""
echo "✅ Starting Flask server..."
echo "🌐 Access the system at: http://localhost:5000"
echo ""
python app.py
