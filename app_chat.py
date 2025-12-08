import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1" 
os.environ["CPU_NUM_THREADS"] = "4"

from flask import Flask, request, jsonify, send_from_directory
import cv2
import numpy as np
import json
from werkzeug.utils import secure_filename
from datetime import datetime
import shutil
import uuid
from typing import Dict, List

# 导入 P&ID Agent
from pid_agent import PIDAgent
from generate_high_quality_image import generate_high_quality_pdf_image

app = Flask(__name__, static_folder='static')
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'results'
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024  # 64MB

# 初始化 P&ID Agent
agent = PIDAgent(
    api_key="sk-IYLMgHfIK0ms4xaU70C061B0912640C5Ae518a03296082A8",
    base_url="https://aihubmix.com/v1"
)

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)
os.makedirs('static', exist_ok=True)

@app.route('/')
def index():
    return send_from_directory('.', 'index_chat.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    """
    对话接口：用户发送消息，Agent 智能响应
    """
    try:
        data = request.json
        session_id = data.get('session_id')
        message = data.get('message')
        image_path = data.get('image_path')  # 可选
        
        if not session_id:
            session_id = str(uuid.uuid4())
        
        if not message:
            return jsonify({'error': 'Missing message'}), 400
        
        # 调用 Agent
        response = agent.chat(session_id, message, image_path)
        
        return jsonify({
            'session_id': session_id,
            'response': response
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/upload_image', methods=['POST'])
def upload_image():
    """
    上传图片（支持 PDF 和图片格式）
    """
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        
        file = request.files['file']
        session_id = request.form.get('session_id', str(uuid.uuid4()))
        
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 根据文件类型处理
        if filename.lower().endswith('.pdf'):
            # PDF 文件
            task_id = f"pid_{timestamp}"
            task_dir = os.path.join(app.config['RESULTS_FOLDER'], task_id)
            os.makedirs(task_dir, exist_ok=True)
            
            pdf_path = os.path.join(task_dir, filename)
            file.save(pdf_path)
            
            # 转换为图片
            image_filename = "pid_image.png"
            image_path = os.path.join(task_dir, image_filename)
            generate_high_quality_pdf_image(pdf_path, image_path, resolution=300, enhance=True)
            
        else:
            # 图片文件
            task_id = f"img_{timestamp}"
            task_dir = os.path.join(app.config['RESULTS_FOLDER'], task_id)
            os.makedirs(task_dir, exist_ok=True)
            
            image_filename = filename
            image_path = os.path.join(task_dir, image_filename)
            file.save(image_path)
        
        # 获取图片信息
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        height, width = (img.shape[0], img.shape[1]) if img is not None else (0, 0)
        
        return jsonify({
            'session_id': session_id,
            'image_path': image_path,
            'image_url': f"/results/{task_id}/{image_filename}",
            'image_width': width,
            'image_height': height
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/history/<session_id>', methods=['GET'])
def get_history(session_id):
    """
    获取对话历史
    """
    try:
        history = agent.get_conversation_history(session_id)
        
        # 过滤掉系统消息和工具消息，只返回用户和助手的对话
        filtered_history = []
        for msg in history:
            if msg['role'] in ['user', 'assistant']:
                filtered_history.append({
                    'role': msg['role'],
                    'content': msg.get('content', '')
                })
        
        return jsonify({
            'session_id': session_id,
            'history': filtered_history
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/clear/<session_id>', methods=['POST'])
def clear_conversation(session_id):
    """
    清空对话历史
    """
    try:
        agent.clear_conversation(session_id)
        return jsonify({
            'success': True,
            'message': 'Conversation cleared'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/results/<path:filename>')
def serve_results(filename):
    return send_from_directory(app.config['RESULTS_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
