"""
Vision Engine: 使用计算机视觉方法检测 P&ID 图中的设备和管道
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple

class VisionEngine:
    def __init__(self, yolov8_model_path=None):
        """
        初始化视觉引擎
        Args:
            yolov8_model_path: YOLO模型路径（可选）
        """
        self.model = None
        if yolov8_model_path:
            try:
                from ultralytics import YOLO
                self.model = YOLO(yolov8_model_path)
            except:
                print("Warning: YOLO model not loaded, using fallback detection")
    
    def process(self, image_path: str) -> Dict:
        """
        处理图像，检测设备和管道
        Args:
            image_path: 图像路径
        Returns:
            检测结果字典
        """
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        
        if self.model is not None:
            # 使用 YOLO 检测
            results = self.model(img)
            return self._parse_yolo_results(results)
        else:
            # 使用传统 CV 方法作为后备
            return self._fallback_detection(img)
    
    def _parse_yolo_results(self, results) -> Dict:
        """解析 YOLO 检测结果"""
        instruments = []
        pipelines = []
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                
                obj = {
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': conf,
                    'class_id': cls
                }
                
                # 根据类别分类（需要根据实际模型调整）
                if cls in [0, 1, 2]:  # 假设 0-2 是仪表类
                    instruments.append(obj)
                else:
                    pipelines.append(obj)
        
        return {
            'instruments': instruments,
            'pipelines': pipelines,
            'shapes': []
        }
    
    def _fallback_detection(self, img) -> Dict:
        """传统CV方法的后备检测"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 简单的轮廓检测
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        instruments = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 100 < area < 10000:  # 过滤噪声
                x, y, w, h = cv2.boundingRect(cnt)
                instruments.append({
                    'bbox': [x, y, x+w, y+h],
                    'confidence': 0.5,
                    'class_id': 0
                })
        
        return {
            'instruments': instruments,
            'pipelines': [],
            'shapes': []
        }
