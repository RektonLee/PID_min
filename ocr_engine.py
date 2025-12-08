"""
OCR Engine - 文本识别引擎
使用PaddleOCR进行文本提取
"""

from paddleocr import PaddleOCR
from typing import Dict, List, Optional
import cv2
import numpy as np
import json


class OCREngine:
    """OCR文本识别引擎"""
    
    def __init__(self, use_gpu: bool = False):
        """
        初始化OCR引擎
        
        Args:
            use_gpu: 是否使用GPU
        """
        self.ocr = PaddleOCR(
            use_angle_cls=False,
            lang='ch',
            use_gpu=use_gpu,
            show_log=False
        )
    
    def extract_text(self, image_path: str) -> Dict:
        """
        从图像中提取文本
        
        Args:
            image_path: 图像路径
            
        Returns:
            包含OCR结果的字典
        """
        # 读取图像
        img = cv2.imread(image_path)
        if img is None:
            # 尝试用numpy读取（支持中文路径）
            img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # 执行OCR
        result = self.ocr.ocr(image_path, cls=False)
        
        ocr_results = {
            'texts': [],
            'text_regions': []
        }
        
        if result and result[0]:
            for line in result[0]:
                if line:
                    box = line[0]  # 四个点的坐标
                    text = line[1][0]  # 识别的文本
                    confidence = line[1][1]  # 置信度
                    
                    # 计算边界框
                    x_coords = [pt[0] for pt in box]
                    y_coords = [pt[1] for pt in box]
                    x_min, x_max = int(min(x_coords)), int(max(x_coords))
                    y_min, y_max = int(min(y_coords)), int(max(y_coords))
                    
                    ocr_results['texts'].append({
                        'text': text,
                        'confidence': float(confidence),
                        'bbox': [x_min, y_min, x_max, y_max],
                        'polygon': [[int(pt[0]), int(pt[1])] for pt in box]
                    })
                    
                    ocr_results['text_regions'].append({
                        'text': text,
                        'bbox': [x_min, y_min, x_max, y_max],
                        'confidence': float(confidence)
                    })
        
        return ocr_results
