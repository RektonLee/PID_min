"""
Vision Engine - CV视觉处理引擎
用于检测P&ID图中的几何元素（圆形、矩形、线条等）
"""

import cv2
import numpy as np
from typing import Dict, List, Optional
import json


class VisionEngine:
    """视觉处理引擎，使用CV方法检测P&ID图中的实体"""
    
    def __init__(self, yolov8_model_path: Optional[str] = None):
        """
        初始化视觉引擎
        
        Args:
            yolov8_model_path: YOLOv8模型路径（可选，如果为None则使用传统CV方法）
        """
        self.yolov8_model_path = yolov8_model_path
        self.model = None
        
        # 如果提供了模型路径，可以加载YOLO模型
        # if yolov8_model_path:
        #     from ultralytics import YOLO
        #     self.model = YOLO(yolov8_model_path)
    
    def process(self, image_path: str) -> Dict:
        """
        处理图像，检测P&ID图中的实体
        
        Args:
            image_path: 图像路径
            
        Returns:
            包含检测结果的字典
        """
        # 读取图像
        img = cv2.imread(image_path)
        if img is None:
            # 尝试用numpy读取（支持中文路径）
            img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        height, width = img.shape[:2]
        
        results = {
            'circles': [],
            'rectangles': [],
            'lines': [],
            'image_size': [width, height]
        }
        
        # 检测圆形（仪表）
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=30,
            param1=50,
            param2=30,
            minRadius=5,
            maxRadius=100
        )
        
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for i, circle in enumerate(circles[0, :]):
                x, y, r = circle
                results['circles'].append({
                    'id': f"circle_{i}",
                    'type': 'circle',
                    'center': [int(x), int(y)],
                    'radius': int(r),
                    'bbox': [int(x-r), int(y-r), int(x+r), int(y+r)]
                })
        
        # 检测矩形（设备）- 使用轮廓检测
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        rect_count = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 100:  # 过滤小轮廓
                continue
            
            # 获取边界矩形
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = float(w) / h if h > 0 else 0
            
            # 过滤接近矩形的轮廓
            if 0.3 < aspect_ratio < 3.0 and area > 500:
                results['rectangles'].append({
                    'id': f"rect_{rect_count}",
                    'type': 'rectangle',
                    'bbox': [x, y, x+w, y+h],
                    'center': [x + w//2, y + h//2],
                    'area': float(area)
                })
                rect_count += 1
        
        # 检测线条（管道）- 使用Hough线变换
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi/180,
            threshold=50,
            minLineLength=20,
            maxLineGap=10
        )
        
        if lines is not None:
            for i, line in enumerate(lines):
                x1, y1, x2, y2 = line[0]
                # 计算边界框
                x_min, x_max = min(x1, x2), max(x1, x2)
                y_min, y_max = min(y1, y2), max(y1, y2)
                
                results['lines'].append({
                    'id': f"line_{i}",
                    'type': 'line',
                    'start': [int(x1), int(y1)],
                    'end': [int(x2), int(y2)],
                    'bbox': [x_min, y_min, x_max, y_max],
                    'length': float(np.sqrt((x2-x1)**2 + (y2-y1)**2))
                })
        
        return results
