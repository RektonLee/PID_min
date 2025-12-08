import os
import base64
from flask import Flask, request, jsonify, send_from_directory
import cv2
import numpy as np
import json
from werkzeug.utils import secure_filename
from datetime import datetime
import shutil
from typing import Dict, List, Tuple, Any, Optional

# 环境变量：CPU推理
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["CPU_NUM_THREADS"] = "4"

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
        image_size = (img.shape[0], img.shape[1])  # h, w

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


@app.route('/llm_agent', methods=['POST'])
def llm_agent():
    """
    纯LLM识图agent:
    - 默认同时跑 CV/OCR，将结果与图像一起提供给LLM
    - 支持仅用原图，或附带裁剪区域
    - 返回LLM直接生成的结果
    """
    try:
        data = request.json or {}
        task_id = data.get('task_id')
        crop_data = data.get('crop')
        use_cv = data.get('use_cv', True)
        use_ocr = data.get('use_ocr', True)
        extra_prompt = data.get('prompt') or data.get('extra_prompt')
        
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
        if img is None:
            return jsonify({'error': 'Failed to read image'}), 500
        image_size = (img.shape[0], img.shape[1])  # h, w
        
        # 选择性执行 CV / OCR
        vision_results: Any = []
        ocr_results: Any = []
        if use_cv:
            vision_results = vision_engine.process(work_image_path)
        if use_ocr:
            ocr_results = ocr_engine.extract_text(work_image_path)
        
        # 构造多模态上下文
        image_b64 = _encode_image_base64(work_image_path)
        agent_payload = {
            'task_id': task_id,
            'timestamp': datetime.now().isoformat(),
            'image_size': {'height': image_size[0], 'width': image_size[1]},
            'image_base64': image_b64,
            'vision_results': vision_results,
            'ocr_results': ocr_results
        }
        if crop_data:
            agent_payload['crop'] = crop_data
        
        # 调用 LLM agent
        agent_result = _run_llm_agent(agent_payload, extra_prompt)
        
        # 保存结果
        output_json_path = os.path.join(task_dir, "llm_agent_result.json")
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump({
                'input': agent_payload,
                'prompt': extra_prompt,
                'result': agent_result,
                'use_cv': use_cv,
                'use_ocr': use_ocr
            }, f, ensure_ascii=False, indent=2)
        
        return jsonify({
            'image_url': f"/results/{task_id}/pid_work.png",
            'agent_result': agent_result,
            'context_used': {
                'use_cv': use_cv,
                'use_ocr': use_ocr,
                'has_image': image_b64 is not None
            },
            'raw_json_url': f"/results/{task_id}/llm_agent_result.json"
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
            'id': f"inst_{inst.get('_id', hash(str(inst)))}",  # 确保有ID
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


def _encode_image_base64(image_path: str, max_side: int = 1200) -> Optional[str]:
    """
    将图像压缩后编码为base64，避免直接传输超大图
    """
    data = np.fromfile(image_path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        new_size = (int(w * scale), int(h * scale))
        img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
    
    ok, buffer = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return None
    return base64.b64encode(buffer).decode('utf-8')


def _run_llm_agent(agent_payload: Dict[str, Any], extra_prompt: Optional[str] = None) -> Any:
    """
    兼容式调用：优先使用 run_agent，没有则回退 adjudicate
    """
    if extra_prompt:
        agent_payload['user_prompt'] = extra_prompt
    
    if hasattr(llm_referee, "run_agent"):
        return llm_referee.run_agent(agent_payload)
    if hasattr(llm_referee, "adjudicate"):
        return llm_referee.adjudicate({
            'mode': 'llm_agent',
            'payload': agent_payload
        })
    raise RuntimeError("LLM agent entrypoint not available.")


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
