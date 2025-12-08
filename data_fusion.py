"""
Data Fusion: 融合多源数据，提升识别准确性
"""
from typing import Dict, List, Tuple

class DataFusion:
    def __init__(self):
        pass
    
    def fuse(self, topology_results: Dict, ocr_results: List[Dict], image_size: Tuple[int, int]) -> Dict:
        """
        融合拓扑结构和OCR结果
        Args:
            topology_results: 拓扑分析结果
            ocr_results: OCR结果
            image_size: 图像尺寸 (height, width)
        Returns:
            融合后的结果
        """
        # 深拷贝以避免修改原始数据
        import copy
        fused = copy.deepcopy(topology_results)
        
        # 为仪表添加更详细的标签信息
        for inst in fused.get('instruments', []):
            self._enrich_instrument(inst, ocr_results)
        
        # 为管道添加标签信息
        for pipe in fused.get('pipelines', []):
            self._enrich_pipeline(pipe, ocr_results)
        
        # 添加图像元数据
        fused['metadata'] = {
            'image_size': image_size,
            'total_instruments': len(fused.get('instruments', [])),
            'total_pipelines': len(fused.get('pipelines', [])),
            'total_text_regions': len(ocr_results)
        }
        
        return fused
    
    def _enrich_instrument(self, instrument: Dict, ocr_results: List[Dict]):
        """为仪表添加更多信息"""
        bbox = instrument['bbox']
        
        # 查找bbox内的所有文本
        texts_inside = []
        for ocr in ocr_results:
            if self._bbox_contains(bbox, ocr['bbox']):
                texts_inside.append(ocr['text'])
        
        if texts_inside:
            instrument['texts'] = texts_inside
            # 尝试识别仪表类型
            instrument['inferred_type'] = self._infer_instrument_type(texts_inside)
    
    def _enrich_pipeline(self, pipeline: Dict, ocr_results: List[Dict]):
        """为管道添加更多信息"""
        bbox = pipeline['bbox']
        
        # 查找附近的标签
        nearby_texts = []
        for ocr in ocr_results:
            if self._is_near(bbox, ocr['bbox'], threshold=30):
                nearby_texts.append(ocr['text'])
        
        if nearby_texts:
            pipeline['nearby_labels'] = nearby_texts
    
    def _bbox_contains(self, outer: List[int], inner: List[int]) -> bool:
        """判断一个bbox是否包含另一个"""
        ox1, oy1, ox2, oy2 = outer
        ix1, iy1, ix2, iy2 = inner
        return ox1 <= ix1 and oy1 <= iy1 and ox2 >= ix2 and oy2 >= iy2
    
    def _is_near(self, bbox1: List[int], bbox2: List[int], threshold: int) -> bool:
        """判断两个bbox是否接近"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # 计算中心点距离
        c1_x, c1_y = (x1_1 + x2_1) / 2, (y1_1 + y2_1) / 2
        c2_x, c2_y = (x1_2 + x2_2) / 2, (y1_2 + y2_2) / 2
        
        import math
        dist = math.sqrt((c1_x - c2_x)**2 + (c1_y - c2_y)**2)
        return dist < threshold
    
    def _infer_instrument_type(self, texts: List[str]) -> str:
        """根据文本推断仪表类型"""
        text_combined = ' '.join(texts).upper()
        
        if 'P' in text_combined or 'PRESSURE' in text_combined:
            return 'pressure_indicator'
        elif 'T' in text_combined or 'TEMP' in text_combined:
            return 'temperature_indicator'
        elif 'F' in text_combined or 'FLOW' in text_combined:
            return 'flow_indicator'
        elif 'L' in text_combined or 'LEVEL' in text_combined:
            return 'level_indicator'
        else:
            return 'unknown'
