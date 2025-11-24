"""
P&ID连接关系分析器
基于几何关系和CV方法分析仪表-设备-管路之间的连接关系
"""

import numpy as np
import json
import os
import cv2
from typing import List, Dict, Tuple, Any, Optional
from datetime import datetime

class PIDConnectionAnalyzer:
    """
    P&ID连接关系分析器
    分析仪表、设备、管路之间的连接关系
    """
    
    def __init__(self, fused_data: List[Dict], image_path: Optional[str] = None):
        """
        初始化分析器
        
        Args:
            fused_data: 融合后的实体数据（包含circles, rectangles, lines）
            image_path: 图像路径（可选，如果提供则启用CV连接检测）
        """
        self.fused_data = fused_data
        self.circles = [item for item in fused_data if item['type'] == 'circle']
        self.rectangles = [item for item in fused_data if item['type'] == 'rectangle']
        self.lines = [item for item in fused_data if item['type'] == 'line']
        
        # CV连接检测相关
        self.image_path = image_path
        self.image = None
        self.gray_image = None
        self.cv_connection_lines = []
        self.cv_connections = {}
        
        if image_path and os.path.exists(image_path):
            self._load_image_for_cv()
        
    def point_to_line_distance(self, point: List[int], 
                                line_start: List[int], 
                                line_end: List[int]) -> float:
        """
        计算点到线段的最短距离
        
        Args:
            point: 点坐标 [x, y]
            line_start: 线段起点 [x, y]
            line_end: 线段终点 [x, y]
            
        Returns:
            点到线段的最短距离
        """
        point = np.array(point)
        line_start = np.array(line_start)
        line_end = np.array(line_end)
        
        # 计算线段向量
        line_vec = line_end - line_start
        line_len = np.linalg.norm(line_vec)
        
        if line_len == 0:
            # 线段退化为点
            return np.linalg.norm(point - line_start)
        
        # 计算投影参数
        t = np.dot(point - line_start, line_vec) / (line_len ** 2)
        
        # 限制t在[0, 1]范围内
        t = max(0, min(1, t))
        
        # 计算线段上最近的点
        closest_point = line_start + t * line_vec
        
        # 返回距离
        return np.linalg.norm(point - closest_point)
    
    def line_intersection(self, line1_start: List[int], line1_end: List[int],
                         line2_start: List[int], line2_end: List[int],
                         tolerance: float = 5.0) -> Tuple[bool, List[float]]:
        """
        判断两条线段是否相交，并返回交点
        
        Args:
            line1_start, line1_end: 第一条线段的起点和终点
            line2_start, line2_end: 第二条线段的起点和终点
            tolerance: 容差，如果两条线段端点距离小于容差，认为相交
            
        Returns:
            (是否相交, 交点坐标)
        """
        # 检查端点是否接近（容差内）
        if self.point_to_line_distance(line1_start, line2_start, line2_end) < tolerance:
            return True, list(line1_start)
        
        if self.point_to_line_distance(line1_end, line2_start, line2_end) < tolerance:
            return True, list(line1_end)
        
        if self.point_to_line_distance(line2_start, line1_start, line1_end) < tolerance:
            return True, list(line2_start)
        
        if self.point_to_line_distance(line2_end, line1_start, line1_end) < tolerance:
            return True, list(line2_end)
        
        # 使用向量方法判断线段相交
        p1, p2 = np.array(line1_start), np.array(line1_end)
        p3, p4 = np.array(line2_start), np.array(line2_end)
        
        # 计算叉积
        d1 = np.cross(p4 - p3, p1 - p3)
        d2 = np.cross(p4 - p3, p2 - p3)
        d3 = np.cross(p2 - p1, p3 - p1)
        d4 = np.cross(p2 - p1, p4 - p1)
        
        # 如果叉积异号，则线段相交
        if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
           ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
            # 计算交点 - 需要处理分母为零的情况
            denominator = np.dot(p2 - p1, p4 - p3)
            
            # 检查分母是否为零（线段平行或共线）
            if abs(denominator) < 1e-10:
                # 线段平行或共线，使用中点作为交点
                mid1 = (p1 + p2) / 2
                mid2 = (p3 + p4) / 2
                intersection = (mid1 + mid2) / 2
                return True, list(intersection)
            
            # 使用参数方程计算交点
            t = np.dot(p3 - p1, p4 - p3) / denominator
            intersection = p1 + t * (p2 - p1)
            return True, list(intersection)
        
        return False, [0, 0]
    
    def circle_line_connection(self, circle: Dict, line: Dict, 
                              connection_threshold: float = None) -> Tuple[bool, float]:
        """
        判断圆形（仪表）是否连接到线条（管路）
        
        Args:
            circle: 圆形实体
            line: 线条实体
            connection_threshold: 连接阈值（默认使用圆的半径）
            
        Returns:
            (是否连接, 距离)
        """
        circle_center = circle['center']
        circle_radius = circle['radius']
        
        # 如果没有指定阈值，使用圆的半径作为阈值
        if connection_threshold is None:
            connection_threshold = circle_radius * 1.5
        
        # 计算圆心到线段的距离
        distance = self.point_to_line_distance(
            circle_center, 
            line['start'], 
            line['end']
        )
        
        # 如果距离小于阈值，认为连接
        is_connected = distance <= connection_threshold
        
        return is_connected, distance
    
    def rectangle_line_connection(self, rectangle: Dict, line: Dict,
                                   connection_threshold: float = 10.0) -> Tuple[bool, float]:
        """
        判断矩形（设备）是否连接到线条（管路）
        
        Args:
            rectangle: 矩形实体
            line: 线条实体
            connection_threshold: 连接阈值（像素）
            
        Returns:
            (是否连接, 距离)
        """
        bbox = rectangle['bbox']
        x1, y1, x2, y2 = bbox
        
        # 计算矩形的四个边
        rect_edges = [
            ([x1, y1], [x2, y1]),  # 上边
            ([x2, y1], [x2, y2]),  # 右边
            ([x2, y2], [x1, y2]),  # 下边
            ([x1, y2], [x1, y1]),  # 左边
        ]
        
        # 检查管线是否与矩形的任一边相交或接近
        min_distance = float('inf')
        has_connection = False
        
        for edge_start, edge_end in rect_edges:
            # 检查线段是否与矩形边相交
            is_intersect, intersection = self.line_intersection(
                line['start'], line['end'],
                edge_start, edge_end,
                tolerance=connection_threshold
            )
            
            if is_intersect:
                has_connection = True
                distance = 0
            else:
                # 计算管线到矩形边的最小距离
                distance = self.point_to_line_distance(
                    line['start'], edge_start, edge_end
                )
                distance = min(distance, self.point_to_line_distance(
                    line['end'], edge_start, edge_end
                ))
            
            if distance < min_distance:
                min_distance = distance
            
            if min_distance <= connection_threshold:
                has_connection = True
        
        return has_connection, min_distance
    
    def _load_image_for_cv(self):
        """加载图像用于CV检测"""
        try:
            self.image = cv2.imread(self.image_path)
            if self.image is not None:
                self.gray_image = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
                print(f"✅ 已加载图像用于CV连接检测: {self.image_path}")
        except Exception as e:
            print(f"⚠️ 加载图像失败，将仅使用几何方法: {e}")
            self.image_path = None
    
    def detect_cv_connection_lines(self,
                                   min_length: int = 5,
                                   max_length: int = 100,
                                   canny_low: int = 50,
                                   canny_high: int = 150,
                                   hough_threshold: int = 50,
                                   min_line_length: int = 5,
                                   max_line_gap: int = 5) -> List[Dict]:
        """
        使用CV方法检测短连接线（仪表与管道之间的引线）
        
        Args:
            min_length: 最短线段长度（像素）
            max_length: 最长线段长度（像素）
            canny_low: Canny边缘检测低阈值
            canny_high: Canny边缘检测高阈值
            hough_threshold: Hough线变换阈值
            min_line_length: Hough线变换最小线段长度
            max_line_gap: Hough线变换最大线段间隙
            
        Returns:
            检测到的短连接线列表
        """
        if self.gray_image is None:
            print("⚠️ 未加载图像，无法进行CV连接检测")
            return []
        
        print("🔍 使用CV方法检测短连接线...")
        
        # 边缘检测
        edges = cv2.Canny(self.gray_image, canny_low, canny_high)
        
        # 使用Hough线变换检测所有线段（包括短线段）
        detected_lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi/180,
            threshold=hough_threshold,
            minLineLength=min_line_length,
            maxLineGap=max_line_gap
        )
        
        connection_lines = []
        
        if detected_lines is not None:
            for line in detected_lines:
                x1, y1, x2, y2 = line[0]
                
                # 计算线段长度
                length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                
                # 只保留长度在指定范围内的线段（短连接线）
                if min_length <= length <= max_length:
                    connection_lines.append({
                        'type': 'connection_line',
                        'start': [int(x1), int(y1)],
                        'end': [int(x2), int(y2)],
                        'length': float(length),
                        'center': [int((x1+x2)/2), int((y1+y2)/2)],
                        'angle': float(np.arctan2(y2-y1, x2-x1) * 180 / np.pi)
                    })
        
        self.cv_connection_lines = connection_lines
        print(f"✅ CV检测到 {len(connection_lines)} 条短连接线")
        return connection_lines
    
    def _find_cv_connections(self,
                            circle_radius_tolerance: float = 1.5,
                            line_endpoint_tolerance: float = 10.0) -> Dict:
        """
        通过短连接线找到仪表与管道的连接关系（内部方法）
        
        Args:
            circle_radius_tolerance: 圆形半径容差
            line_endpoint_tolerance: 线段端点容差
            
        Returns:
            连接关系字典
        """
        if not self.cv_connection_lines:
            return {}
        
        connections = {}
        
        # 为每个圆形初始化连接信息
        for circle in self.circles:
            circle_id = circle.get('id', f"circle_{self.circles.index(circle)}")
            connections[circle_id] = {
                'circle': circle,
                'connected_lines': [],
                'connection_count': 0
            }
        
        # 对每条短连接线，检查它是否连接了圆形和管道
        for conn_line in self.cv_connection_lines:
            line_start = np.array(conn_line['start'])
            line_end = np.array(conn_line['end'])
            
            connected_circle = None
            connected_pipeline = None
            
            # 检查连接线是否连接到圆形（仪表）
            for circle in self.circles:
                circle_center = np.array(circle['center'])
                circle_radius = circle['radius']
                threshold = circle_radius * circle_radius_tolerance
                
                dist_start = np.linalg.norm(line_start - circle_center)
                dist_end = np.linalg.norm(line_end - circle_center)
                
                if dist_start <= threshold or dist_end <= threshold:
                    connected_circle = circle
                    break
            
            # 检查连接线是否连接到管道
            for pipeline in self.lines:
                pipeline_start = np.array(pipeline['start'])
                pipeline_end = np.array(pipeline['end'])
                
                dist1 = self.point_to_line_distance(list(line_start), list(pipeline_start), list(pipeline_end))
                dist2 = self.point_to_line_distance(list(line_end), list(pipeline_start), list(pipeline_end))
                
                min_dist = min(dist1, dist2)
                
                if min_dist <= line_endpoint_tolerance:
                    connected_pipeline = pipeline
                    break
            
            # 如果连接线同时连接了圆形和管道，记录连接关系
            if connected_circle and connected_pipeline:
                circle_id = connected_circle.get('id', f"circle_{self.circles.index(connected_circle)}")
                pipeline_id = connected_pipeline.get('id', f"line_{self.lines.index(connected_pipeline)}")
                
                circle_center = np.array(connected_circle['center'])
                dist_to_circle = min(
                    np.linalg.norm(line_start - circle_center),
                    np.linalg.norm(line_end - circle_center)
                )
                
                pipeline_start = np.array(connected_pipeline['start'])
                pipeline_end = np.array(connected_pipeline['end'])
                dist_to_pipeline = min(
                    self.point_to_line_distance(list(line_start), list(pipeline_start), list(pipeline_end)),
                    self.point_to_line_distance(list(line_end), list(pipeline_start), list(pipeline_end))
                )
                
                connection_info = {
                    'line_id': pipeline_id,
                    'line': connected_pipeline,
                    'connection_line': conn_line,
                    'distance': float(dist_to_circle + dist_to_pipeline),
                    'cv_detected': True,  # 标记为CV检测到的连接
                    'connection_quality': float(1.0 / (1.0 + dist_to_circle + dist_to_pipeline))
                }
                
                # 检查是否已存在连接
                existing = False
                for existing_conn in connections[circle_id]['connected_lines']:
                    if existing_conn['line_id'] == pipeline_id:
                        # 如果新连接质量更好，替换旧的
                        if connection_info['connection_quality'] > existing_conn.get('connection_quality', 0):
                            connections[circle_id]['connected_lines'].remove(existing_conn)
                        else:
                            existing = True
                        break
                
                if not existing:
                    connections[circle_id]['connected_lines'].append(connection_info)
                    connections[circle_id]['connection_count'] += 1
        
        # 按连接质量排序
        for circle_id in connections:
            connections[circle_id]['connected_lines'].sort(
                key=lambda x: x.get('connection_quality', 0),
                reverse=True
            )
        
        return connections
    
    def analyze_circle_connections(self, connection_threshold_factor: float = 1.5, 
                                   use_cv: bool = True) -> Dict:
        """
        分析所有圆形（仪表）与线条（管路）的连接关系
        优先使用CV方法检测连接线，如果没有检测到则使用几何距离方法
        
        Args:
            connection_threshold_factor: 连接阈值因子（相对于圆半径）
            use_cv: 是否使用CV方法（需要提供image_path）
            
        Returns:
            连接关系字典
        """
        connections = {}
        
        # 如果启用CV且已加载图像，先尝试CV检测
        cv_connections = {}
        if use_cv and self.gray_image is not None:
            # 检测短连接线
            if not self.cv_connection_lines:
                self.detect_cv_connection_lines()
            
            # 通过短连接线找到连接关系
            if self.cv_connection_lines:
                cv_connections = self._find_cv_connections()
                print(f"✅ CV方法找到 {sum(c['connection_count'] for c in cv_connections.values())} 个连接")
        
        # 初始化所有圆形的连接信息
        for circle in self.circles:
            circle_id = circle.get('id', f"circle_{self.circles.index(circle)}")
            connections[circle_id] = {
                'circle': circle,
                'connected_lines': [],
                'connection_count': 0
            }
            
            # 如果CV检测到了连接，优先使用
            if circle_id in cv_connections and cv_connections[circle_id]['connection_count'] > 0:
                connections[circle_id] = cv_connections[circle_id].copy()
            else:
                # 否则使用几何距离方法
                for line in self.lines:
                    threshold = circle['radius'] * connection_threshold_factor
                    is_connected, distance = self.circle_line_connection(
                        circle, line, threshold
                    )
                    
                    if is_connected:
                        connections[circle_id]['connected_lines'].append({
                            'line_id': line.get('id', f"line_{self.lines.index(line)}"),
                            'line': line,
                            'distance': float(distance),
                            'cv_detected': False  # 标记为几何方法检测
                        })
                        connections[circle_id]['connection_count'] += 1
                
                # 按距离排序
                connections[circle_id]['connected_lines'].sort(
                    key=lambda x: x['distance']
                )
        
        # 保存CV连接结果供后续使用
        self.cv_connections = cv_connections
        
        return connections
    
    def analyze_rectangle_connections(self, connection_threshold: float = 15.0) -> Dict:
        """
        分析所有矩形（设备）与线条（管路）的连接关系
        
        Args:
            connection_threshold: 连接阈值（像素）
            
        Returns:
            连接关系字典
        """
        connections = {}
        
        for rectangle in self.rectangles:
            rect_id = rectangle['id']
            connections[rect_id] = {
                'rectangle': rectangle,
                'connected_lines': [],
                'connection_count': 0
            }
            
            for line in self.lines:
                is_connected, distance = self.rectangle_line_connection(
                    rectangle, line, connection_threshold
                )
                
                if is_connected:
                    connections[rect_id]['connected_lines'].append({
                        'line_id': line['id'],
                        'line': line,
                        'distance': float(distance)
                    })
                    connections[rect_id]['connection_count'] += 1
            
            # 按距离排序
            connections[rect_id]['connected_lines'].sort(
                key=lambda x: x['distance']
            )
        
        return connections
    
    def analyze_line_connections(self, connection_threshold: float = 10.0) -> Dict:
        """
        分析线条（管路）之间的连接关系
        
        Args:
            connection_threshold: 连接阈值（像素）
            
        Returns:
            连接关系字典
        """
        connections = {}
        
        for i, line1 in enumerate(self.lines):
            line1_id = line1['id']
            connections[line1_id] = {
                'line': line1,
                'connected_lines': [],
                'connection_count': 0
            }
            
            for j, line2 in enumerate(self.lines):
                if i >= j:  # 避免重复计算
                    continue
                
                is_intersect, intersection = self.line_intersection(
                    line1['start'], line1['end'],
                    line2['start'], line2['end'],
                    tolerance=connection_threshold
                )
                
                if is_intersect:
                    # 计算连接点距离（使用两个线段端点的最小距离）
                    min_dist = min(
                        np.linalg.norm(np.array(line1['start']) - np.array(line2['start'])),
                        np.linalg.norm(np.array(line1['start']) - np.array(line2['end'])),
                        np.linalg.norm(np.array(line1['end']) - np.array(line2['start'])),
                        np.linalg.norm(np.array(line1['end']) - np.array(line2['end']))
                    )
                    
                    connections[line1_id]['connected_lines'].append({
                        'line_id': line2['id'],
                        'line': line2,
                        'intersection': list(intersection),
                        'distance': float(min_dist)
                    })
                    connections[line1_id]['connection_count'] += 1
        
        return connections
    
    def analyze_all_connections(self, 
                                circle_threshold_factor: float = 1.5,
                                rectangle_threshold: float = 15.0,
                                line_threshold: float = 10.0) -> Dict:
        """
        分析所有连接关系
        
        Args:
            circle_threshold_factor: 圆形连接阈值因子
            rectangle_threshold: 矩形连接阈值
            line_threshold: 线条连接阈值
            
        Returns:
            完整的连接关系字典
        """
        print("🔗 开始分析连接关系...")
        
        # 分析各类连接
        circle_connections = self.analyze_circle_connections(circle_threshold_factor)
        rectangle_connections = self.analyze_rectangle_connections(rectangle_threshold)
        line_connections = self.analyze_line_connections(line_threshold)
        
        # 构建完整连接图
        all_connections = {
            'metadata': {
                'analysis_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'total_circles': len(self.circles),
                'total_rectangles': len(self.rectangles),
                'total_lines': len(self.lines)
            },
            'statistics': {
                'circles_with_connections': sum(1 for c in circle_connections.values() 
                                              if c['connection_count'] > 0),
                'rectangles_with_connections': sum(1 for r in rectangle_connections.values() 
                                                  if r['connection_count'] > 0),
                'lines_with_connections': sum(1 for l in line_connections.values() 
                                             if l['connection_count'] > 0),
            },
            'connections': {
                'circle_to_line': circle_connections,
                'rectangle_to_line': rectangle_connections,
                'line_to_line': line_connections
            }
        }
        
        print(f"✅ 连接分析完成")
        print(f"   仪表-管路连接: {all_connections['statistics']['circles_with_connections']}/{len(self.circles)}")
        print(f"   设备-管路连接: {all_connections['statistics']['rectangles_with_connections']}/{len(self.rectangles)}")
        print(f"   管路-管路连接: {all_connections['statistics']['lines_with_connections']}/{len(self.lines)}")
        
        return all_connections

    # ========== 候选连接生成（Rule-First） ==========
    def _safe_get_label(self, item: Dict) -> str:
        """获取实体的文本标签（若不存在返回空串）。"""
        return str(item.get('label') or '').strip()

    def _same_line_tag(self, instrument_label: str, line_label: str) -> bool:
        """简易同线号判定：存在较长公共数字序列或完全子串匹配。"""
        if not instrument_label or not line_label:
            return False
        instrument_label = instrument_label.upper()
        line_label = line_label.upper()
        # 直接子串
        if instrument_label in line_label or line_label in instrument_label:
            return True
        # 数字序列交集
        import re
        nums_i = re.findall(r"\d{3,}", instrument_label)
        nums_l = set(re.findall(r"\d{3,}", line_label))
        return any(n in nums_l for n in nums_i)

    def generate_candidates(self, max_targets_per_source: int = 5,
                            search_radius: float = 400.0) -> Dict:
        """
        为每个仪表（圆形）生成候选连接目标（管线优先，设备喷嘴缺失则用设备边界）。
        输出结构：{"candidates": [...]}，含 evidence 特征。
        """
        candidates = []

        # 预取便于计算的线条端点集合
        for circle in self.circles:
            source_id = circle['id']
            source_label = self._safe_get_label(circle)
            center = circle['center']
            radius = circle['radius']

            # 1) 近邻管线（按点到线段距离排序）
            line_scored = []
            for line in self.lines:
                dist = self.point_to_line_distance(center, line['start'], line['end'])
                if dist <= max(search_radius, radius * 3):
                    same_tag = self._same_line_tag(source_label, self._safe_get_label(line))
                    # 检查是否有CV检测到的连接线
                    has_cv_connection = False
                    if self.cv_connections:
                        circle_id = circle.get('id', f"circle_{self.circles.index(circle)}")
                        if circle_id in self.cv_connections:
                            for conn in self.cv_connections[circle_id]['connected_lines']:
                                if conn['line_id'] == line.get('id', f"line_{self.lines.index(line)}"):
                                    has_cv_connection = True
                                    break
                    
                    line_scored.append({
                        'entity': line,
                        'geom_dist': float(dist),
                        'same_line_tag': bool(same_tag),
                        'leader_line': bool(has_cv_connection),  # 使用CV检测结果
                        'symbol_match_score': 0.0       # 占位，后续可接视觉相似度
                    })
            line_scored.sort(key=lambda x: (x['geom_dist'], not x['same_line_tag']))
            line_scored = line_scored[:max_targets_per_source]

            # 2) 可选：与设备边界的最近距离（粗粒度 nozzle 候选）
            rect_scored = []
            for rect in self.rectangles:
                bbox = rect['bbox']
                # 简化：用中心到矩形的曼哈顿距离近似（更快），或采样四边最短距离
                x, y = center
                x1, y1, x2, y2 = bbox
                dx = 0 if x1 <= x <= x2 else min(abs(x - x1), abs(x - x2))
                dy = 0 if y1 <= y <= y2 else min(abs(y - y1), abs(y - y2))
                dist = float((dx**2 + dy**2) ** 0.5)
                if dist <= search_radius:
                    rect_scored.append({
                        'entity': rect,
                        'geom_dist': dist,
                        'same_line_tag': False,
                        'leader_line': False,
                        'symbol_match_score': 0.0
                    })
            rect_scored.sort(key=lambda x: x['geom_dist'])
            rect_scored = rect_scored[:max_targets_per_source]

            # 组装候选
            targets = []
            evidence = {
                'geom_dist': [],
                'same_line_tag': [],
                'leader_line': [],
                'symbol_match_score': []
            }
            for item in (line_scored + rect_scored):
                tgt = item['entity']
                targets.append(tgt['id'])
                evidence['geom_dist'].append(round(item['geom_dist'], 2))
                evidence['same_line_tag'].append(bool(item['same_line_tag']))
                evidence['leader_line'].append(bool(item['leader_line']))
                evidence['symbol_match_score'].append(float(item['symbol_match_score']))

            if targets:
                candidates.append({
                    'source': source_id,
                    'role': 'SENSES',
                    'targets': targets,
                    'evidence': evidence
                })

        return {'candidates': candidates}

    def build_llm_payloads(self, candidates: Dict,
                            neighbor_hops: int = 1) -> Dict:
        """
        根据候选生成 LLM 判定输入 payload（局部子图摘要）。
        仅包含必要字段以控制上下文长度。
        """
        # 构建快速索引
        id_to_item = {it['id']: it for it in (self.circles + self.rectangles + self.lines)}

        def summarize_entity(item: Dict) -> Dict:
            base = {
                'id': item['id'],
                'type': item['type'],
                'label': self._safe_get_label(item)
            }
            if item['type'] == 'line':
                base.update({'start': item['start'], 'end': item['end']})
            else:
                base.update({'center': item.get('center')})
            return base

        # 简易邻居：基于几何近邻（阈值）
        def find_neighbors(item: Dict, threshold: float = 120.0) -> List[Dict]:
            neighbors = []
            if item['type'] == 'line':
                pts = [item['start'], item['end']]
                for other in (self.circles + self.rectangles):
                    c = other['center']
                    if any(np.linalg.norm(np.array(c) - np.array(p)) <= threshold for p in pts):
                        neighbors.append(other)
            else:
                c = item['center']
                for line in self.lines:
                    d = self.point_to_line_distance(c, line['start'], line['end'])
                    if d <= threshold:
                        neighbors.append(line)
            return neighbors

        payloads = []
        for c in candidates.get('candidates', []):
            source = id_to_item.get(c['source'])
            if not source:
                continue
            target_objs = [id_to_item.get(tid) for tid in c['targets'] if tid in id_to_item]

            # 邻域摘要
            local_set = set([source['id']] + [t['id'] for t in target_objs if t])
            frontier = [source]
            for _ in range(neighbor_hops):
                new_frontier = []
                for node in frontier:
                    for nb in find_neighbors(node):
                        if nb['id'] not in local_set:
                            local_set.add(nb['id'])
                            new_frontier.append(nb)
                frontier = new_frontier
            local_graph = [summarize_entity(id_to_item[nid]) for nid in local_set]

            # 目标特征整理
            target_features = []
            for tid, dist, same_tag, leader, score in zip(
                c['targets'],
                c['evidence']['geom_dist'],
                c['evidence']['same_line_tag'],
                c['evidence']['leader_line'],
                c['evidence']['symbol_match_score']
            ):
                tgt = id_to_item.get(tid)
                if not tgt:
                    continue
                target_features.append({
                    'id': tid,
                    'type': tgt['type'],
                    'features': {
                        'geom_dist': dist,
                        'same_line_tag': same_tag,
                        'leader_line': leader,
                        'symbol_match': score
                    }
                })

            payloads.append({
                'source': summarize_entity(source),
                'candidates': target_features,
                'local_graph': local_graph,
                'constraints': [
                    '仪表优先连接管线而非设备实体表面',
                    '存在引线时优先',
                    '同线号更可能连接'
                ]
            })

        return {'payloads': payloads}

    def export_candidates(self, candidates: Dict, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, 'candidates.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(candidates, f, ensure_ascii=False, indent=2)
        print(f"📝 候选连接已导出: {path}")
        return path

    def export_llm_payloads(self, payloads: Dict, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, 'llm_linker_payloads.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(payloads, f, ensure_ascii=False, indent=2)
        print(f"🧠 LLM判定输入已导出: {path}")
        return path
    
    def export_connections(self, connections: Dict, output_path: str = None, 
                          output_dir: str = None) -> str:
        """
        导出连接关系到JSON文件
        
        Args:
            connections: 连接关系字典
            output_path: 输出路径
            output_dir: 输出目录（如果指定，文件会保存在该目录中）
            
        Returns:
            输出文件路径
        """
        # 设置输出目录
        if output_dir is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_dir = f"pid_connections_{timestamp}"
        
        os.makedirs(output_dir, exist_ok=True)
        
        if output_path is None:
            output_path = os.path.join(output_dir, "pid_connections.json")
        else:
            # 如果提供了相对路径，也放到输出目录
            if not os.path.isabs(output_path):
                output_path = os.path.join(output_dir, output_path)
        
        # 简化输出格式（只保留必要信息）
        simplified = {
            'metadata': connections['metadata'],
            'statistics': connections['statistics'],
            'connections': {}
        }
        
        # 简化圆形连接
        simplified['connections']['instruments'] = []
        for circle_id, conn_data in connections['connections']['circle_to_line'].items():
            circle = conn_data['circle']
            simplified['connections']['instruments'].append({
                'id': circle_id,
                'label': circle.get('label', 'No Label'),
                'position': circle['center'],
                'connected_pipelines': [
                    {
                        'id': cl['line_id'],
                        'label': cl['line'].get('label', 'No Label'),
                        'distance': cl['distance']
                    }
                    for cl in conn_data['connected_lines'][:5]  # 最多5个连接
                ]
            })
        
        # 简化矩形连接
        simplified['connections']['equipments'] = []
        for rect_id, conn_data in connections['connections']['rectangle_to_line'].items():
            rect = conn_data['rectangle']
            simplified['connections']['equipments'].append({
                'id': rect_id,
                'label': rect.get('label', 'No Label'),
                'position': rect['center'],
                'connected_pipelines': [
                    {
                        'id': cl['line_id'],
                        'label': cl['line'].get('label', 'No Label'),
                        'distance': cl['distance']
                    }
                    for cl in conn_data['connected_lines'][:5]
                ]
            })
        
        # 简化线条连接
        simplified['connections']['pipelines'] = []
        for line_id, conn_data in connections['connections']['line_to_line'].items():
            line = conn_data['line']
            simplified['connections']['pipelines'].append({
                'id': line_id,
                'label': line.get('label', 'No Label'),
                'start': line['start'],
                'end': line['end'],
                'connected_pipelines': [
                    {
                        'id': cl['line_id'],
                        'label': cl['line'].get('label', 'No Label'),
                        'intersection': cl.get('intersection', [])
                    }
                    for cl in conn_data['connected_lines'][:5]
                ]
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(simplified, f, ensure_ascii=False, indent=2)
        
        print(f"💾 连接关系已导出: {output_path}")
        print(f"📁 输出目录: {output_dir}")
        return output_path


def main():
    """
    主函数 - 示例用法
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='P&ID连接关系分析器')
    parser.add_argument('--fused-data', type=str, default='fused_pid_results.json',
                       help='融合数据JSON文件路径')
    parser.add_argument('--image', type=str, default=None,
                       help='图像路径（可选，提供则启用CV连接检测）')
    
    args = parser.parse_args()
    
    print("🎯 P&ID连接关系分析器")
    print("=" * 60)
    
    # 加载融合后的数据
    fused_data_path = args.fused_data
    
    try:
        with open(fused_data_path, 'r', encoding='utf-8') as f:
            fused_data = json.load(f)
        
        # 创建分析器（如果提供了图像路径，启用CV检测）
        analyzer = PIDConnectionAnalyzer(fused_data, image_path=args.image)
        
        # 分析所有连接关系
        connections = analyzer.analyze_all_connections()
        
        # 导出结果
        output_path = analyzer.export_connections(connections)
        
        print(f"\n✅ 分析完成！")
        print(f"📁 输出文件: {output_path}")
        
        # 统计CV检测的连接数
        if analyzer.cv_connections:
            cv_count = sum(c['connection_count'] for c in analyzer.cv_connections.values())
            geom_count = sum(
                1 for circle_id, conn_data in connections['connections']['circle_to_line'].items()
                for conn in conn_data['connected_lines']
                if not conn.get('cv_detected', False)
            )
            print(f"\n📊 连接检测统计:")
            print(f"   CV方法检测: {cv_count} 个连接")
            print(f"   几何方法检测: {geom_count} 个连接")
        
    except FileNotFoundError:
        print(f"❌ 文件不存在: {fused_data_path}")
        print("请先运行 run_pid_viewer.py 生成融合数据")
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

