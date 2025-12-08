"""
Topology Solver: 分析 P&ID 图的拓扑结构
"""
from typing import Dict, List
import numpy as np

class TopologySolver:
    def __init__(self):
        pass
    
    def build_topology(self, vision_results: Dict, ocr_results: List[Dict]) -> Dict:
        """
        构建拓扑结构
        Args:
            vision_results: 视觉检测结果
            ocr_results: OCR结果
        Returns:
            拓扑结构字典
        """
        # 为每个检测对象分配 ID
        instruments = vision_results.get('instruments', [])
        pipelines = vision_results.get('pipelines', [])
        
        # 添加唯一 ID
        for i, inst in enumerate(instruments):
            inst['_id'] = f"inst_{i}"
            inst['label'] = self._find_nearby_label(inst['bbox'], ocr_results)
        
        for i, pipe in enumerate(pipelines):
            pipe['_id'] = f"pipe_{i}"
            pipe['label'] = self._find_nearby_label(pipe['bbox'], ocr_results)
        
        # 分析连接关系
        connections = self._analyze_connections(instruments, pipelines)
        
        return {
            'instruments': instruments,
            'pipelines': pipelines,
            'connections': connections,
            'text_regions': ocr_results
        }
    
    def _find_nearby_label(self, bbox: List[int], ocr_results: List[Dict], threshold=50) -> str:
        """查找附近的文本标签"""
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        nearest_text = ""
        min_dist = float('inf')
        
        for ocr in ocr_results:
            ox1, oy1, ox2, oy2 = ocr['bbox']
            ocr_center_x = (ox1 + ox2) / 2
            ocr_center_y = (oy1 + oy2) / 2
            
            dist = np.sqrt((center_x - ocr_center_x)**2 + (center_y - ocr_center_y)**2)
            
            if dist < min_dist and dist < threshold:
                min_dist = dist
                nearest_text = ocr['text']
        
        return nearest_text
    
    def _analyze_connections(self, instruments: List[Dict], pipelines: List[Dict]) -> List[Dict]:
        """分析设备和管道之间的连接关系"""
        connections = []
        
        # 简单的距离判断
        for inst in instruments:
            for pipe in pipelines:
                if self._is_connected(inst['bbox'], pipe['bbox']):
                    connections.append({
                        'from': inst['_id'],
                        'to': pipe['_id'],
                        'type': 'instrument_to_pipe'
                    })
        
        return connections
    
    def _is_connected(self, bbox1: List[int], bbox2: List[int], threshold=20) -> bool:
        """判断两个bbox是否连接"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # 简单的重叠或接近判断
        horizontal_overlap = not (x2_1 < x1_2 - threshold or x2_2 < x1_1 - threshold)
        vertical_overlap = not (y2_1 < y1_2 - threshold or y2_2 < y1_1 - threshold)
        
        return horizontal_overlap and vertical_overlap
