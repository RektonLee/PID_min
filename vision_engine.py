"""
Vision Engine - 视觉引擎
使用YOLO等模型进行目标检测和识别
"""

import cv2
import numpy as np
from typing import Dict, List, Optional
import json

class VisionEngine:
    """视觉引擎，负责图像中的目标检测"""
    
    def __init__(self, yolov8_model_path: Optional[str] = None):
        """
        初始化视觉引擎
        
        Args:
            yolov8_model_path: YOLO模型路径，如果为None则使用基础CV方法
        """
        self.model_path = yolov8_model_path
        self.model = None
        
        # 如果提供了模型路径，加载模型
        if yolov8_model_path:
            try:
                from ultralytics import YOLO
                self.model = YOLO(yolov8_model_path)
            except ImportError:
                print("⚠️ ultralytics未安装，使用基础CV方法")
            except Exception as e:
                print(f"⚠️ 加载YOLO模型失败: {e}，使用基础CV方法")
    
    def process(self, image_path: str) -> Dict:
        """
        处理图像，检测P&ID中的实体
        
        Args:
            image_path: 图像路径
            
        Returns:
            包含检测结果的字典
        """
        img = cv2.imread(image_path)
        if img is None:
            # 尝试用PIL读取
            from PIL import Image
            pil_img = Image.open(image_path)
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        if self.model:
            # 使用YOLO模型
            results = self.model(image_path)
            return self._parse_yolo_results(results, img.shape)
        else:
            # 使用基础CV方法（模板匹配、轮廓检测等）
            return self._basic_cv_detection(img)
    
    def _parse_yolo_results(self, results, image_shape: tuple) -> Dict:
        """解析YOLO结果"""
        h, w = image_shape[:2]
        detections = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                label = result.names[cls] if hasattr(result, 'names') else f"class_{cls}"
                
                detections.append({
                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                    'confidence': conf,
                    'class': label,
                    'class_id': cls
                })
        
        return {
            'detections': detections,
            'image_shape': [h, w]
        }
    
    def _basic_cv_detection(self, img: np.ndarray) -> Dict:
        """
        基础CV检测方法（当没有YOLO模型时使用）
        使用轮廓检测、模板匹配等方法
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        # 简单的轮廓检测作为示例
        # 实际应用中需要更复杂的逻辑
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        for i, contour in enumerate(contours[:50]):  # 限制数量
            x, y, w_box, h_box = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            
            # 过滤太小的区域
            if area > 100 and w_box > 10 and h_box > 10:
                detections.append({
                    'bbox': [float(x), float(y), float(x + w_box), float(y + h_box)],
                    'confidence': min(0.8, area / (w * h)),
                    'class': 'unknown',
                    'class_id': -1
                })
        
        return {
            'detections': detections,
            'image_shape': [h, w]
        }
