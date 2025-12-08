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
from pid_llm_agent import PIDLLMAgent

# 导入原有工具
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

# 初始化纯LLM Agent
llm_agent = PIDLLMAgent(
    api_key="sk-IYLMgHfIK0ms4xaU70C061B0912640C5Ae518a03296082A8",
    base_url="https://aihubmix.com/v1",
    model="gpt-4o"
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
    纯LLM Agent处理流程
    支持多模态输入：原始图片 + CV结果 + OCR结果
    """
    try:
        data = request.json
        task_id = data.get('task_id')
        crop_data = data.get('crop')
        use_cv_ocr = data.get('use_cv_ocr', True)  # 默认使用CV和OCR预处理
        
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
        image_size = (img.shape[0], img.shape[1])  # h, w
        
        cv_results = None
        ocr_results = None
        
        # 可选：先进行CV和OCR处理
        if use_cv_ocr:
            # === CV处理 ===
            try:
                vision_results = vision_engine.process(work_image_path)
                cv_results = vision_results
            except Exception as e:
                print(f"⚠️ CV处理失败: {e}")
                cv_results = None
            
            # === OCR处理 ===
            try:
                ocr_results = ocr_engine.extract_text(work_image_path)
            except Exception as e:
                print(f"⚠️ OCR处理失败: {e}")
                ocr_results = None
        
        # === LLM Agent分析 ===
        llm_result = llm_agent.analyze_with_llm(
            image_path=work_image_path,
            cv_results=cv_results,
            ocr_results=ocr_results,
            use_multimodal=True
        )
        
        # 保存LLM结果
        llm_output_path = os.path.join(task_dir, "llm_agent_result.json")
        with open(llm_output_path, 'w', encoding='utf-8') as f:
            json.dump(llm_result, f, ensure_ascii=False, indent=2)
        
        # 如果LLM返回成功，构造前端可视化数据
        if llm_result.get('success'):
            result_data = llm_result.get('result', {})
            web_data = _prepare_llm_web_response(result_data, image_size)
            
            return jsonify({
                'success': True,
                'image_url': f"/results/{task_id}/pid_work.png",
                'entities': web_data,
                'raw_json_url': f"/results/{task_id}/llm_agent_result.json",
                'used_cv_ocr': use_cv_ocr
            })
        else:
            return jsonify({
                'success': False,
                'error': llm_result.get('error', 'Unknown error'),
                'raw_response': llm_result.get('raw_response', ''),
                'raw_json_url': f"/results/{task_id}/llm_agent_result.json"
            }), 500
        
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
            'type': '仪表',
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
            'type': '管道',
            'pos': to_pct(pipe['bbox']),
            'description': f"Type: {pipe.get('class', 'main_pipe')}"
        })

    return web_entities

def _prepare_llm_web_response(llm_result: Dict, image_size: Tuple[int, int]) -> List[Dict]:
    """
    将LLM返回的结果转换为前端绘图所需的格式
    """
    h, w = image_size
    web_entities = []
    
    def to_pct_from_center(center, default_size=50):
        """从中心点计算百分比位置"""
        x, y = center[0], center[1]
        return {
            'top': round((y - default_size/2) / h * 100, 2),
            'left': round((x - default_size/2) / w * 100, 2),
            'width': round(default_size / w * 100, 2),
            'height': round(default_size / h * 100, 2)
        }
    
    def to_pct_from_bbox(bbox):
        """从边界框计算百分比位置"""
        if len(bbox) >= 4:
            x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
        else:
            return {'top': 0, 'left': 0, 'width': 0, 'height': 0}
        return {
            'top': round(y1 / h * 100, 2),
            'left': round(x1 / w * 100, 2),
            'width': round((x2 - x1) / w * 100, 2),
            'height': round((y2 - y1) / h * 100, 2)
        }
    
    # Instruments
    for inst in llm_result.get('instruments', []):
        position = inst.get('position', [w//2, h//2])
        if isinstance(position, list) and len(position) >= 2:
            bbox = [position[0] - 20, position[1] - 20, position[0] + 20, position[1] + 20]
        else:
            bbox = [0, 0, 50, 50]
        
        web_entities.append({
            'id': f"inst_{inst.get('id', hash(str(inst)))}",
            'name': inst.get('label', 'Instrument'),
            'type': '仪表',
            'pos': to_pct_from_bbox(bbox),
            'description': f"Label: {inst.get('label', 'N/A')}, Type: {inst.get('type', 'N/A')}"
        })
    
    # Equipments
    for eq in llm_result.get('equipments', []):
        position = eq.get('position', [w//2, h//2])
        if isinstance(position, list) and len(position) >= 2:
            bbox = [position[0] - 30, position[1] - 30, position[0] + 30, position[1] + 30]
        else:
            bbox = [0, 0, 60, 60]
        
        web_entities.append({
            'id': f"eq_{eq.get('id', hash(str(eq)))}",
            'name': eq.get('label', 'Equipment'),
            'type': '设备',
            'pos': to_pct_from_bbox(bbox),
            'description': f"Label: {eq.get('label', 'N/A')}, Type: {eq.get('type', 'N/A')}"
        })
    
    # Pipelines
    for pipe in llm_result.get('pipelines', []):
        start = pipe.get('start', [0, 0])
        end = pipe.get('end', [0, 0])
        if isinstance(start, list) and len(start) >= 2 and isinstance(end, list) and len(end) >= 2:
            x_min = min(start[0], end[0])
            x_max = max(start[0], end[0])
            y_min = min(start[1], end[1])
            y_max = max(start[1], end[1])
            # 为线条添加一些宽度
            padding = 5
            bbox = [x_min - padding, y_min - padding, x_max + padding, y_max + padding]
        else:
            bbox = [0, 0, 100, 10]
        
        web_entities.append({
            'id': f"pipe_{pipe.get('id', hash(str(pipe)))}",
            'name': pipe.get('label', 'Pipeline'),
            'type': '管道',
            'pos': to_pct_from_bbox(bbox),
            'description': f"Label: {pipe.get('label', 'N/A')}, Type: {pipe.get('type', 'N/A')}"
        })
    
    return web_entities

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
