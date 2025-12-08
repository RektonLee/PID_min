#!/bin/bash

echo "🤖 Starting P&ID Analysis Assistant - Chat Mode"
echo ""

# 检查依赖
echo "📦 Checking dependencies..."
if ! python3 -c "import flask" 2>/dev/null; then
    echo "❌ Flask not found. Installing dependencies..."
    pip3 install -r requirements.txt
fi

# 创建必要的目录
echo "📁 Creating necessary directories..."
mkdir -p uploads
mkdir -p results
mkdir -p static

# 启动服务
echo ""
echo "✅ Starting Chat Server..."
echo "🌐 Access the assistant at: http://localhost:5000"
echo "💡 This is a conversational AI agent that can analyze P&ID diagrams"
echo ""
python3 app_chat.py
