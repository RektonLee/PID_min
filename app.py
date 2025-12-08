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
from typing import Dict, List, Tuple

# 导入新模块
from vision_engine import VisionEngine
from ocr_engine import OCREngine
from topology_solver import TopologySolver
from data_fusion import DataFusion
from llm_referee import LLMReferee

# 导入原有工具
from generate_high_quality_image import generate_high_quality_pdf_image, crop_image_by_coordinates

app = Flask(__name__, static_folder='results')
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'results'
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024  # 64MB max size

# 初始化引擎 (单例模式以复用模型)
vision_engine = VisionEngine(yolov8_model_path=None)
ocr_engine = OCREngine(use_gpu=False)
topology_solver = TopologySolver()
data_fusion = DataFusion()

# 使用用户提供的 Key 初始化 LLM Referee
llm_referee = LLMReferee(
    api_key="sk-IYLMgHfIK0ms4xaU70C061B0912640C5Ae518a03296082A8",
    base_url="https://aihubmix.com/v1"
)

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and file.filename.lower().endswith('.pdf'):
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        task_id = f"{os.path.splitext(filename)[0]}_{timestamp}"
        task_dir = os.path.join(app.config['RESULTS_FOLDER'], task_id)
        os.makedirs(task_dir, exist_ok=True)
        
        pdf_path = os.path.join(task_dir, filename)
        file.save(pdf_path)
        
        try:
            image_filename = "pid_original.png"
            image_path = os.path.join(task_dir, image_filename)
            # 保持原有转换逻辑
            generate_high_quality_pdf_image(pdf_path, image_path, resolution=300, enhance=True)
            
            img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            height, width = (img.shape[0], img.shape[1]) if img is not None else (0, 0)
            
            return jsonify({
                'task_id': task_id,
                'image_url': f"/results/{task_id}/{image_filename}",
                'image_width': width,
                'image_height': height
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500
            
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/process', methods=['POST'])
def process_image():
    """
    核心处理流程: Vision -> OCR -> Topology -> Fusion -> Referee
    """
    try:
        data = request.json
        task_id = data.get('task_id')
        crop_data = data.get('crop')
        
        if not task_id:
            return jsonify({'error': 'Missing task_id'}), 400
            
        task_dir = os.path.join(app.config['RESULTS_FOLDER'], task_id)
        original_image_path = os.path.join(task_dir, "pid_original.png")
        work_image_path = os.path.join(task_dir, "pid_work.png")
        
        if not os.path.exists(original_image_path):
            return jsonify({'error': 'Image not found'}), 404
            
        # 复制工作副本
        shutil.copy2(original_image_path, work_image_path)
        
        # 处理裁剪
        if crop_data:
            x, y = int(crop_data['x']), int(crop_data['y'])
            w, h = int(crop_data['width']), int(crop_data['height'])
            if w > 10 and h > 10:
                crop_image_by_coordinates(work_image_path, x, y, w, h)

        # 获取图像尺寸
        img = cv2.imdecode(np.fromfile(work_image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        image_size = (img.shape[0], img.shape[1]) # h, w

        # === 1. Vision Engine (The Eyes) ===
        vision_results = vision_engine.process(work_image_path)
        
        # === 2. OCR Engine (The Reader) ===
        ocr_results = ocr_engine.extract_text(work_image_path)
        
        # === 3. Topology Solver (The Brain) ===
        topology_results = topology_solver.build_topology(vision_results, ocr_results)
        
        # === 4. Data Fusion ===
        fused_results = data_fusion.fuse(topology_results, ocr_results, image_size)
        
        # === 5. LLM Referee (Optional) ===
        final_results = llm_referee.adjudicate(fused_results)
        
        # 保存最终结果
        output_json_path = os.path.join(task_dir, "final_result.json")
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(final_results, f, ensure_ascii=False, indent=2)
            
        # 构造前端可视化数据 (适配前端需求)
        web_data = _prepare_web_response(final_results, image_size)
        
        return jsonify({
            'image_url': f"/results/{task_id}/pid_work.png",
            'entities': web_data,
            'raw_json_url': f"/results/{task_id}/final_result.json"
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/process_llm_agent', methods=['POST'])
def process_llm_agent():
    """
    纯LLM Agent处理流程: 支持直接读图或CV+OCR+LLM多模态融合
    这是一个P&ID识图agent，可以：
    1. 直接上传PDF图片，LLM直接读图
    2. 先进行CV和OCR处理，然后将多模态结果作为context给LLM
    """
    try:
        data = request.json
        task_id = data.get('task_id')
        crop_data = data.get('crop')
        use_multimodal = data.get('use_multimodal', True)  # 默认使用多模态
        
        if not task_id:
            return jsonify({'error': 'Missing task_id'}), 400
            
        task_dir = os.path.join(app.config['RESULTS_FOLDER'], task_id)
        original_image_path = os.path.join(task_dir, "pid_original.png")
        work_image_path = os.path.join(task_dir, "pid_work_llm.png")
        
        if not os.path.exists(original_image_path):
            return jsonify({'error': 'Image not found'}), 404
            
        # 复制工作副本
        shutil.copy2(original_image_path, work_image_path)
        
        # 处理裁剪
        if crop_data:
            x, y = int(crop_data['x']), int(crop_data['y'])
            w, h = int(crop_data['width']), int(crop_data['height'])
            if w > 10 and h > 10:
                crop_image_by_coordinates(work_image_path, x, y, w, h)

        # 获取图像尺寸
        img = cv2.imdecode(np.fromfile(work_image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        image_size = (img.shape[0], img.shape[1]) # h, w
        
        if use_multimodal:
            # 多模态模式：CV + OCR + LLM
            print("🔍 使用多模态模式：CV + OCR + LLM")
            
            # === 1. Vision Engine ===
            vision_results = vision_engine.process(work_image_path)
            
            # === 2. OCR Engine ===
            ocr_results = ocr_engine.extract_text(work_image_path)
            
            # === 3. LLM处理（将CV和OCR结果作为context） ===
            final_results = llm_referee.process_with_image(
                work_image_path,
                vision_results,
                ocr_results
            )
        else:
            # 纯LLM模式：直接读图
            print("🔍 使用纯LLM模式：直接读图")
            
            # 直接调用LLM处理图像
            final_results = llm_referee.process_with_image(
                work_image_path,
                {'detections': []},  # 空的CV结果
                {'texts': []}        # 空的OCR结果
            )
        
        # 确保结果格式正确
        if 'instruments' not in final_results:
            final_results['instruments'] = []
        if 'pipelines' not in final_results:
            final_results['pipelines'] = []
        if 'valves' not in final_results:
            final_results['valves'] = []
        if 'other' not in final_results:
            final_results['other'] = []
        
        # 保存最终结果
        output_json_path = os.path.join(task_dir, "final_result_llm.json")
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(final_results, f, ensure_ascii=False, indent=2)
            
        # 构造前端可视化数据
        web_data = _prepare_web_response(final_results, image_size)
        
        return jsonify({
            'image_url': f"/results/{task_id}/pid_work_llm.png",
            'entities': web_data,
            'raw_json_url': f"/results/{task_id}/final_result_llm.json",
            'mode': 'multimodal' if use_multimodal else 'pure_llm'
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/results/<path:filename>')
def serve_results(filename):
    return send_from_directory(app.config['RESULTS_FOLDER'], filename)

def _prepare_web_response(final_results: Dict, image_size: Tuple[int, int]) -> List[Dict]:
    """
    将后端标准 JSON 转换为前端绘图所需的格式
    """
    h, w = image_size
    web_entities = []
    
    def to_pct(bbox):
        x1, y1, x2, y2 = bbox
        return {
            'top': round(y1 / h * 100, 2),
            'left': round(x1 / w * 100, 2),
            'width': round((x2 - x1) / w * 100, 2),
            'height': round((y2 - y1) / h * 100, 2)
        }

    # Instruments
    for inst in final_results.get('instruments', []):
        web_entities.append({
            'id': f"inst_{inst.get('_id', hash(str(inst)))}",
            'name': inst.get('label', 'Instrument'),
            'type': '仪表',
            'pos': to_pct(inst['bbox']),
            'description': f"Label: {inst.get('label', 'N/A')}"
        })

    # Pipelines
    for pipe in final_results.get('pipelines', []):
        web_entities.append({
            'id': f"pipe_{pipe.get('_id', hash(str(pipe)))}",
            'name': pipe.get('label', 'Pipeline'),
            'type': '管道',
            'pos': to_pct(pipe['bbox']),
            'description': f"Type: {pipe.get('class', 'main_pipe')}"
        })
    
    # Valves
    for valve in final_results.get('valves', []):
        web_entities.append({
            'id': f"valve_{valve.get('_id', hash(str(valve)))}",
            'name': valve.get('label', 'Valve'),
            'type': '阀门',
            'pos': to_pct(valve['bbox']),
            'description': f"Type: {valve.get('type', 'unknown')}"
        })
    
    # Other
    for other in final_results.get('other', []):
        web_entities.append({
            'id': f"other_{other.get('_id', hash(str(other)))}",
            'name': other.get('label', 'Other'),
            'type': '其他',
            'pos': to_pct(other['bbox']),
            'description': f"Type: {other.get('type', 'unknown')}"
        })

    return web_entities

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
