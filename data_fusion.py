"""
Data Fusion - 数据融合
融合视觉检测和OCR结果
"""

from typing import Dict, List, Tuple

class DataFusion:
    """数据融合模块，整合多模态结果"""
    
    def __init__(self):
        """初始化数据融合模块"""
        pass
    
    def fuse(self, topology_results: Dict, ocr_results: Dict, image_size: Tuple[int, int]) -> Dict:
        """
        融合拓扑结果和OCR结果
        
        Args:
            topology_results: 拓扑分析结果
            ocr_results: OCR识别结果
            image_size: 图像尺寸 (h, w)
            
        Returns:
            融合后的结果
        """
        # 将OCR文本与检测框关联
        instruments = self._associate_text_with_boxes(
            topology_results.get('instruments', []),
            ocr_results.get('texts', [])
        )
        
        pipelines = topology_results.get('pipelines', [])
        valves = topology_results.get('valves', [])
        other = topology_results.get('other', [])
        
        # 为每个实体添加唯一ID
        entity_id = 0
        for inst in instruments:
            inst['_id'] = entity_id
            entity_id += 1
        
        for pipe in pipelines:
            pipe['_id'] = entity_id
            entity_id += 1
        
        for valve in valves:
            valve['_id'] = entity_id
            entity_id += 1
        
        for oth in other:
            oth['_id'] = entity_id
            entity_id += 1
        
        return {
            'instruments': instruments,
            'pipelines': pipelines,
            'valves': valves,
            'other': other,
            'connections': topology_results.get('connections', []),
            'image_size': image_size
        }
    
    def _associate_text_with_boxes(self, boxes: List[Dict], texts: List[Dict]) -> List[Dict]:
        """
        将OCR文本与检测框关联
        
        Args:
            boxes: 检测框列表
            texts: OCR文本列表
            
        Returns:
            关联后的检测框列表
        """
        for box in boxes:
            bbox = box['bbox']
            box_center = self._get_center(bbox)
            
            # 找到最近的文本
            best_text = None
            min_distance = float('inf')
            
            for text_info in texts:
                text_bbox = text_info['bbox']
                text_center = self._get_center(text_bbox)
                
                # 计算距离
                distance = self._calculate_distance(box_center, text_center)
                
                # 检查文本是否在框内或附近
                if self._is_text_near_box(text_bbox, bbox) and distance < min_distance:
                    min_distance = distance
                    best_text = text_info['text']
            
            if best_text:
                box['label'] = best_text
            elif 'label' not in box:
                box['label'] = box.get('class', 'unknown')
        
        return boxes
    
    def _get_center(self, bbox: List[float]) -> Tuple[float, float]:
        """获取bbox的中心点"""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    def _calculate_distance(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        """计算两点之间的距离"""
        return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**0.5
    
    def _is_text_near_box(self, text_bbox: List[float], box_bbox: List[float], threshold: float = 30.0) -> bool:
        """判断文本是否在框附近"""
        text_center = self._get_center(text_bbox)
        box_center = self._get_center(box_bbox)
        
        distance = self._calculate_distance(text_center, box_center)
        return distance < threshold
