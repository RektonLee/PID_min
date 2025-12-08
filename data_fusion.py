"""
Data Fusion - 数据融合模块
融合视觉检测和OCR识别的结果
"""

from typing import Dict, List, Tuple


class DataFusion:
    """数据融合模块"""
    
    def __init__(self):
        """初始化数据融合器"""
        pass
    
    def fuse(self, topology_results: Dict, ocr_results: Dict, image_size: Tuple[int, int]) -> Dict:
        """
        融合多源数据
        
        Args:
            topology_results: 拓扑关系结果
            ocr_results: OCR结果
            image_size: 图像尺寸 (h, w)
            
        Returns:
            融合后的结果
        """
        fused = {
            'instruments': [],
            'pipelines': [],
            'equipments': [],
            'texts': ocr_results.get('texts', [])
        }
        
        # 分类实体
        for entity in topology_results.get('entities', []):
            entity_type = entity.get('type', '')
            
            if entity_type == 'circle':
                fused['instruments'].append({
                    '_id': entity.get('id', ''),
                    'label': entity.get('label', ''),
                    'bbox': entity.get('bbox', []),
                    'center': entity.get('center', []),
                    'radius': entity.get('radius', 0)
                })
            elif entity_type == 'line':
                fused['pipelines'].append({
                    '_id': entity.get('id', ''),
                    'label': entity.get('label', ''),
                    'bbox': entity.get('bbox', []),
                    'start': entity.get('start', []),
                    'end': entity.get('end', []),
                    'class': 'main_pipe'
                })
            elif entity_type == 'rectangle':
                fused['equipments'].append({
                    '_id': entity.get('id', ''),
                    'label': entity.get('label', ''),
                    'bbox': entity.get('bbox', []),
                    'center': entity.get('center', [])
                })
        
        return fused
