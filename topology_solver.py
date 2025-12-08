"""
Topology Solver - 拓扑求解器
分析实体之间的连接关系
"""

from typing import Dict, List
import numpy as np

class TopologySolver:
    """拓扑求解器，分析P&ID中实体之间的连接关系"""
    
    def __init__(self):
        """初始化拓扑求解器"""
        pass
    
    def build_topology(self, vision_results: Dict, ocr_results: Dict) -> Dict:
        """
        构建拓扑关系
        
        Args:
            vision_results: 视觉检测结果
            ocr_results: OCR识别结果
            
        Returns:
            包含拓扑关系的字典
        """
        # 简单的拓扑分析逻辑
        # 实际应用中需要更复杂的算法
        
        detections = vision_results.get('detections', [])
        ocr_texts = ocr_results.get('texts', [])
        
        # 分类实体
        instruments = []
        pipelines = []
        valves = []
        other = []
        
        for det in detections:
            cls = det.get('class', 'unknown').lower()
            if 'instrument' in cls or '仪表' in cls:
                instruments.append(det)
            elif 'pipe' in cls or '管道' in cls or 'line' in cls:
                pipelines.append(det)
            elif 'valve' in cls or '阀门' in cls:
                valves.append(det)
            else:
                other.append(det)
        
        # 简单的连接关系分析（基于距离）
        connections = self._analyze_connections(detections)
        
        return {
            'instruments': instruments,
            'pipelines': pipelines,
            'valves': valves,
            'other': other,
            'connections': connections,
            'ocr_texts': ocr_texts
        }
    
    def _analyze_connections(self, detections: List[Dict], threshold: float = 50.0) -> List[Dict]:
        """
        分析实体之间的连接关系
        
        Args:
            detections: 检测结果列表
            threshold: 连接距离阈值（像素）
            
        Returns:
            连接关系列表
        """
        connections = []
        
        for i, det1 in enumerate(detections):
            bbox1 = det1['bbox']
            center1 = self._get_center(bbox1)
            
            for j, det2 in enumerate(detections[i+1:], start=i+1):
                bbox2 = det2['bbox']
                center2 = self._get_center(bbox2)
                
                distance = np.sqrt(
                    (center1[0] - center2[0])**2 + 
                    (center1[1] - center2[1])**2
                )
                
                if distance < threshold:
                    connections.append({
                        'from': i,
                        'to': j,
                        'distance': float(distance),
                        'type': 'nearby'
                    })
        
        return connections
    
    def _get_center(self, bbox: List[float]) -> tuple:
        """获取bbox的中心点"""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
