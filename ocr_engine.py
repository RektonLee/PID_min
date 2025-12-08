"""
OCR Engine: 提取 P&ID 图中的文本信息
"""
import cv2
import numpy as np
from typing import Dict, List

class OCREngine:
    def __init__(self, use_gpu=False):
        """
        初始化 OCR 引擎
        Args:
            use_gpu: 是否使用 GPU
        """
        self.use_gpu = use_gpu
        self.reader = None
        
        try:
            import easyocr
            self.reader = easyocr.Reader(['en', 'ch_sim'], gpu=use_gpu)
        except:
            print("Warning: EasyOCR not available, using fallback OCR")
    
    def extract_text(self, image_path: str) -> List[Dict]:
        """
        从图像中提取文本
        Args:
            image_path: 图像路径
        Returns:
            文本列表，每个元素包含 bbox, text, confidence
        """
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        
        if self.reader is not None:
            results = self.reader.readtext(img)
            return self._parse_easyocr_results(results)
        else:
            return self._fallback_ocr(img)
    
    def _parse_easyocr_results(self, results) -> List[Dict]:
        """解析 EasyOCR 结果"""
        parsed = []
        for bbox, text, conf in results:
            # bbox 是 4 个点的坐标
            x_coords = [point[0] for point in bbox]
            y_coords = [point[1] for point in bbox]
            x1, y1 = int(min(x_coords)), int(min(y_coords))
            x2, y2 = int(max(x_coords)), int(max(y_coords))
            
            parsed.append({
                'bbox': [x1, y1, x2, y2],
                'text': text,
                'confidence': conf
            })
        
        return parsed
    
    def _fallback_ocr(self, img) -> List[Dict]:
        """后备OCR方法（简单实现）"""
        # 这里可以使用 pytesseract 或其他方法
        try:
            import pytesseract
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
            
            results = []
            n_boxes = len(data['text'])
            for i in range(n_boxes):
                if int(data['conf'][i]) > 30:
                    x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                    text = data['text'][i]
                    if text.strip():
                        results.append({
                            'bbox': [x, y, x+w, y+h],
                            'text': text,
                            'confidence': float(data['conf'][i]) / 100
                        })
            return results
        except:
            return []
