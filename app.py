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

# 导入原有工具 (假设仍然可用)
from generate_high_quality_image import generate_high_quality_pdf_image, crop_image_by_coordinates

app = Flask(__name__, static_folder='results')
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'results'
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024  # 64MB max size

# 初始化引擎 (单例模式以复用模型)
# 注意: YOLO 模型路径需根据实际环境配置，这里暂置 None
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

@app.route('/process_with_llm', methods=['POST'])
def process_with_llm():
    """
    纯 LLM 处理模式 - P&ID 识图 Agent
    支持两种模式：
    1. pure: 纯视觉模式，直接让LLM分析图片
    2. enhanced: 增强模式，结合CV+OCR结果让LLM综合分析
    """
    try:
        data = request.json
        task_id = data.get('task_id')
        mode = data.get('mode', 'pure')  # 'pure' 或 'enhanced'
        crop_data = data.get('crop')
        
        if not task_id:
            return jsonify({'error': 'Missing task_id'}), 400
        
        if mode not in ['pure', 'enhanced']:
            return jsonify({'error': 'Invalid mode. Must be "pure" or "enhanced"'}), 400
            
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
        
        if mode == 'pure':
            # === 纯视觉模式：直接让LLM分析图片 ===
            print(f"[LLM Agent] Processing in PURE mode for task {task_id}")
            llm_results = llm_referee.analyze_pid_pure(work_image_path)
        else:
            # === 增强模式：先CV+OCR，然后让LLM综合分析 ===
            print(f"[LLM Agent] Processing in ENHANCED mode for task {task_id}")
            print("[LLM Agent] Step 1: Vision Engine processing...")
            vision_results = vision_engine.process(work_image_path)
            
            print("[LLM Agent] Step 2: OCR Engine extracting text...")
            ocr_results = ocr_engine.extract_text(work_image_path)
            
            print("[LLM Agent] Step 3: LLM analyzing with context...")
            llm_results = llm_referee.analyze_pid_enhanced(
                work_image_path, 
                vision_results, 
                ocr_results
            )
        
        # 保存 LLM 分析结果
        output_json_path = os.path.join(task_dir, f"llm_result_{mode}.json")
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(llm_results, f, ensure_ascii=False, indent=2)
        
        # 构造前端可视化数据
        web_data = _prepare_web_response_from_llm(llm_results, image_size)
        
        return jsonify({
            'mode': mode,
            'image_url': f"/results/{task_id}/pid_work_llm.png",
            'entities': web_data,
            'raw_json_url': f"/results/{task_id}/llm_result_{mode}.json",
            'llm_analysis': llm_results.get('overall_analysis', ''),
            'raw_response': llm_results.get('_raw_response', '')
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
            'id': f"inst_{inst.get('_id', hash(str(inst)))}", # 确保有ID
            'name': inst.get('label', 'Instrument'),
            'type': 'Instrument',
            'pos': to_pct(inst['bbox']),
            'description': f"Label: {inst.get('label', 'N/A')}"
        })

    # Pipelines
    for pipe in final_results.get('pipelines', []):
        # 管道是线，前端可能需要 bbox 来画框，或者 points 来画线
        # 这里简单处理为 bbox
        web_entities.append({
            'id': f"pipe_{pipe.get('_id', hash(str(pipe)))}",
            'name': pipe.get('label', 'Pipeline'),
            'type': 'Pipeline',
            'pos': to_pct(pipe['bbox']),
            'description': f"Type: {pipe.get('class', 'main_pipe')}"
        })

    return web_entities

def _prepare_web_response_from_llm(llm_results: Dict, image_size: Tuple[int, int]) -> List[Dict]:
    """
    将 LLM 分析结果转换为前端可视化格式
    """
    h, w = image_size
    web_entities = []
    
    # 处理 instruments
    for inst in llm_results.get('instruments', []):
        # 如果LLM返回了bbox，使用百分比转换
        if 'bbox' in inst and inst['bbox']:
            bbox = inst['bbox']
            x1, y1, x2, y2 = bbox
            pos = {
                'top': round(y1 / h * 100, 2),
                'left': round(x1 / w * 100, 2),
                'width': round((x2 - x1) / w * 100, 2),
                'height': round((y2 - y1) / h * 100, 2)
            }
        else:
            # 如果没有bbox，使用默认值（LLM纯视觉模式可能没有精确坐标）
            pos = None
        
        web_entities.append({
            'id': inst.get('id', f"llm_inst_{hash(str(inst))}"),
            'name': inst.get('label', 'Instrument'),
            'type': inst.get('type', 'Instrument'),
            'pos': pos,
            'description': inst.get('description', ''),
            'location_text': inst.get('approximate_location', '')
        })
    
    # 处理 pipelines
    for pipe in llm_results.get('pipelines', []):
        web_entities.append({
            'id': pipe.get('id', f"llm_pipe_{hash(str(pipe))}"),
            'name': pipe.get('label', 'Pipeline'),
            'type': 'Pipeline',
            'pos': None,  # 管道通常没有具体bbox
            'description': pipe.get('description', '')
        })
    
    # 处理 valves（如果有）
    for valve in llm_results.get('valves', []):
        web_entities.append({
            'id': valve.get('id', f"llm_valve_{hash(str(valve))}"),
            'name': valve.get('label', 'Valve'),
            'type': valve.get('type', 'Valve'),
            'pos': None,
            'description': valve.get('description', '')
        })
    
    return web_entities

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
