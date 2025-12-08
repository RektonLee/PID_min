"""
Topology Solver - 拓扑关系求解器
基于几何关系构建实体之间的拓扑连接
"""

from typing import Dict, List
import numpy as np


class TopologySolver:
    """拓扑关系求解器"""
    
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
        # 简单的拓扑构建：将OCR文本与最近的视觉实体关联
        topology = {
            'entities': [],
            'connections': []
        }
        
        # 合并视觉实体
        entities = []
        entities.extend(vision_results.get('circles', []))
        entities.extend(vision_results.get('rectangles', []))
        entities.extend(vision_results.get('lines', []))
        
        # 为每个实体匹配最近的文本
        for entity in entities:
            entity_center = entity.get('center', [0, 0])
            if not entity_center:
                # 对于线条，使用中点
                if 'start' in entity and 'end' in entity:
                    x = (entity['start'][0] + entity['end'][0]) // 2
                    y = (entity['start'][1] + entity['end'][1]) // 2
                    entity_center = [x, y]
            
            # 找到最近的文本
            min_dist = float('inf')
            nearest_text = None
            
            for text_region in ocr_results.get('text_regions', []):
                bbox = text_region['bbox']
                text_center = [(bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2]
                dist = np.sqrt((entity_center[0] - text_center[0])**2 + 
                              (entity_center[1] - text_center[1])**2)
                
                if dist < min_dist and dist < 100:  # 距离阈值
                    min_dist = dist
                    nearest_text = text_region['text']
            
            entity_with_label = entity.copy()
            if nearest_text:
                entity_with_label['label'] = nearest_text
            
            topology['entities'].append(entity_with_label)
        
        return topology
