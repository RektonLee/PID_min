"""
配置文件 - 集中管理系统配置
"""

# API 配置
API_CONFIG = {
    "api_key": "sk-IYLMgHfIK0ms4xaU70C061B0912640C5Ae518a03296082A8",
    "base_url": "https://aihubmix.com/v1",
    "model": "gpt-4o",  # 支持视觉的模型
    "max_tokens": 4096,
    "temperature": 0.1
}

# 文件上传配置
UPLOAD_CONFIG = {
    "max_file_size": 64 * 1024 * 1024,  # 64MB
    "allowed_extensions": [".pdf"],
    "upload_folder": "uploads",
    "results_folder": "results"
}

# 图像处理配置
IMAGE_CONFIG = {
    "pdf_resolution": 300,  # DPI
    "enhance": True,
    "max_width": 4000,
    "max_height": 4000
}

# 模型配置
MODEL_CONFIG = {
    "yolo_model_path": None,  # YOLO模型路径，None表示使用传统CV
    "use_gpu": False,  # 是否使用GPU加速OCR
    "ocr_languages": ["en", "ch_sim"],  # OCR支持的语言
}

# 处理配置
PROCESSING_CONFIG = {
    "min_confidence": 0.3,  # 最小置信度阈值
    "min_bbox_size": 100,  # 最小边界框面积
    "max_ocr_texts": 50,  # 传给LLM的最大OCR文本数量
}
