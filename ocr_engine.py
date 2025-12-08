"""
OCR Engine - OCR引擎
使用PaddleOCR进行文本识别
"""

import cv2
import numpy as np
from typing import Dict, List, Optional
import os

class OCREngine:
    """OCR引擎，负责从图像中提取文本"""
    
    def __init__(self, use_gpu: bool = False):
        """
        初始化OCR引擎
        
        Args:
            use_gpu: 是否使用GPU
        """
        self.use_gpu = use_gpu
        self.ocr = None
        self._init_ocr()
    
    def _init_ocr(self):
        """初始化PaddleOCR"""
        try:
            from paddleocr import PaddleOCR
            self.ocr = PaddleOCR(
                use_angle_cls=False,
                lang='ch',
                use_gpu=self.use_gpu,
                show_log=False
            )
        except ImportError:
            print("⚠️ PaddleOCR未安装，OCR功能将不可用")
        except Exception as e:
            print(f"⚠️ 初始化PaddleOCR失败: {e}")
    
    def extract_text(self, image_path: str) -> Dict:
        """
        从图像中提取文本
        
        Args:
            image_path: 图像路径
            
        Returns:
            包含OCR结果的字典
        """
        if self.ocr is None:
            return {
                'texts': [],
                'boxes': [],
                'raw_result': []
            }
        
        try:
            # 读取图像
            img = cv2.imread(image_path)
            if img is None:
                from PIL import Image
                pil_img = Image.open(image_path)
                img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            
            h, w = img.shape[:2]
            
            # 执行OCR
            result = self.ocr.ocr(image_path, cls=False)
            
            texts = []
            boxes = []
            
            if result and result[0]:
                for line in result[0]:
                    if line:
                        box = line[0]  # 四个点的坐标
                        text_info = line[1]  # (文本, 置信度)
                        text = text_info[0] if isinstance(text_info, tuple) else text_info
                        confidence = text_info[1] if isinstance(text_info, tuple) else 1.0
                        
                        # 转换为bbox格式 [x1, y1, x2, y2]
                        x_coords = [pt[0] for pt in box]
                        y_coords = [pt[1] for pt in box]
                        bbox = [
                            float(min(x_coords)),
                            float(min(y_coords)),
                            float(max(x_coords)),
                            float(max(y_coords))
                        ]
                        
                        texts.append({
                            'text': text,
                            'confidence': confidence,
                            'bbox': bbox
                        })
                        boxes.append(bbox)
            
            return {
                'texts': texts,
                'boxes': boxes,
                'raw_result': result,
                'image_shape': [h, w]
            }
            
        except Exception as e:
            print(f"⚠️ OCR处理失败: {e}")
            return {
                'texts': [],
                'boxes': [],
                'raw_result': [],
                'error': str(e)
            }
