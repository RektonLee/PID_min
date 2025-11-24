"""
增强绿色圆形可见性
修改绿色圆形的颜色深度和线条粗细
"""

import cv2
import numpy as np
import json
import os
from typing import List, Dict, Any
from datetime import datetime

class EnhancedPIDExtractor:
    """
    增强可见性的P&ID实体提取器
    绿色圆形更明显
    """
    
    def __init__(self):
        self.image = None
        self.gray_image = None
        self.output_dir = None
        
    def load_image(self, image_path: str):
        """
        加载图像
        """
        print(f"📷 加载图像: {image_path}")
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图像文件不存在: {image_path}")
        
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise ValueError(f"无法加载图像: {image_path}")
        
        self.gray_image = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        print(f"✅ 图像加载成功，尺寸: {self.image.shape}")
        
        return self.image
    
    def detect_circles(self) -> List[Dict]:
        """
        检测圆形符号（仪表）
        """
        print("🔍 检测圆形符号...")
        
        circles = []
        
        # 使用霍夫圆变换
        detected_circles = cv2.HoughCircles(
            self.gray_image,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=50,
            param1=50,
            param2=30,
            minRadius=8,
            maxRadius=80
        )
        
        if detected_circles is not None:
            detected_circles = np.uint16(np.around(detected_circles))
            
            for circle in detected_circles[0, :]:
                x, y, radius = circle
                
                circles.append({
                    'type': 'circle',
                    'center': [int(x), int(y)],
                    'radius': int(radius),
                    'bbox': [int(x-radius), int(y-radius), int(x+radius), int(y+radius)]
                })
        
        print(f"✅ 检测到 {len(circles)} 个圆形")
        return circles
    
    def detect_rectangles(self) -> List[Dict]:
        """
        检测矩形符号（设备）
        """
        print("🔍 检测矩形符号...")
        
        rectangles = []
        
        # 边缘检测
        edges = cv2.Canny(self.gray_image, 50, 150)
        
        # 查找轮廓
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # 计算轮廓面积
            area = cv2.contourArea(contour)
            if area < 200:
                continue
            
            # 获取边界矩形
            x, y, w, h = cv2.boundingRect(contour)
            
            # 计算长宽比
            aspect_ratio = w / h if h > 0 else 0
            
            # 过滤太细长的轮廓
            if 0.3 < aspect_ratio < 3.0:
                rectangles.append({
                    'type': 'rectangle',
                    'bbox': [int(x), int(y), int(x+w), int(y+h)],
                    'center': [int(x+w/2), int(y+h/2)],
                    'area': int(area)
                })
        
        print(f"✅ 检测到 {len(rectangles)} 个矩形")
        return rectangles
    
    def detect_lines(self) -> List[Dict]:
        """
        检测直线（管线）
        """
        print("🔍 检测直线...")
        
        lines = []
        
        # 边缘检测
        edges = cv2.Canny(self.gray_image, 50, 150)
        
        # 霍夫线变换
        detected_lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi/180,
            threshold=150,
            minLineLength=80,
            maxLineGap=15
        )
        
        if detected_lines is not None:
            for line in detected_lines:
                x1, y1, x2, y2 = line[0]
                
                # 计算线段长度
                length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                
                if length > 50:
                    lines.append({
                        'type': 'line',
                        'start': [int(x1), int(y1)],
                        'end': [int(x2), int(y2)],
                        'length': float(length),
                        'center': [int((x1+x2)/2), int((y1+y2)/2)]
                    })
        
        print(f"✅ 检测到 {len(lines)} 条直线")
        return lines
    
    def extract_all_entities(self, image_path: str) -> Dict[str, Any]:
        """
        提取所有实体
        """
        print("🎯 开始P&ID实体提取（增强版）")
        print("=" * 40)
        
        # 加载图像
        self.load_image(image_path)
        
        # 提取各种实体
        circles = self.detect_circles()
        rectangles = self.detect_rectangles()
        lines = self.detect_lines()
        
        # 合并结果
        results = {
            'image_path': image_path,
            'image_size': self.image.shape,
            'circles': circles,
            'rectangles': rectangles,
            'lines': lines,
            'total_entities': len(circles) + len(rectangles) + len(lines)
        }
        
        print(f"\n📊 提取结果统计:")
        print(f"  圆形符号: {len(circles)} 个")
        print(f"  矩形符号: {len(rectangles)} 个")
        print(f"  直线: {len(lines)} 条")
        print(f"  总计: {results['total_entities']} 个实体")
        
        return results
    
    def create_enhanced_visualization(self, results: Dict[str, Any], 
                                    output_path: str = "enhanced_pid_visualization.png"):
        """
        创建增强的可视化（绿色圆形更明显）
        """
        print(f"🎨 创建增强可视化: {output_path}")
        
        # 创建可视化图像
        vis_image = self.image.copy()
        
        # 定义增强的颜色和线条参数
        # 更深的绿色 (BGR格式: 0, 150, 0 是深绿色)
        enhanced_circle_color = (0, 150, 0)    # 深绿色
        rectangle_color = (255, 0, 0)          # 蓝色
        line_color = (0, 0, 255)              # 红色
        
        # 增强的线条粗细
        circle_thickness = 3                   # 圆形线条更粗
        rectangle_thickness = 2                # 矩形线条
        line_thickness = 2                     # 直线线条
        
        # 限制显示数量，但保持真实大小
        max_circles = min(50, len(results['circles']))
        max_rectangles = min(20, len(results['rectangles']))
        max_lines = min(100, len(results['lines']))
        
        # 绘制圆形 - 深绿色，粗线条，保持真实大小
        for circle in results['circles'][:max_circles]:
            center = tuple(circle['center'])
            radius = circle['radius']  # 保持检测到的真实半径
            cv2.circle(vis_image, center, radius, enhanced_circle_color, circle_thickness)
        
        # 绘制矩形 - 保持原有样式
        for rect in results['rectangles'][:max_rectangles]:
            bbox = rect['bbox']
            cv2.rectangle(vis_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), 
                         rectangle_color, rectangle_thickness)
        
        # 绘制直线 - 保持原有样式
        for line in results['lines'][:max_lines]:
            start = tuple(line['start'])
            end = tuple(line['end'])
            cv2.line(vis_image, start, end, line_color, line_thickness)
        
        # 保存结果
        cv2.imwrite(output_path, vis_image)
        print(f"✅ 增强可视化已保存: {output_path}")
        
        return vis_image
    
    def create_very_enhanced_visualization(self, results: Dict[str, Any], 
                                         output_path: str = "very_enhanced_pid_visualization.png"):
        """
        创建非常增强的可视化（绿色圆形非常明显）
        """
        print(f"🎨 创建非常增强可视化: {output_path}")
        
        # 创建可视化图像
        vis_image = self.image.copy()
        
        # 定义非常增强的颜色和线条参数
        # 非常深的绿色 (BGR格式: 0, 100, 0 是非常深的绿色)
        very_enhanced_circle_color = (0, 100, 0)  # 非常深的绿色
        rectangle_color = (255, 0, 0)             # 蓝色
        line_color = (0, 0, 255)                  # 红色
        
        # 非常粗的线条
        circle_thickness = 4                       # 圆形线条非常粗
        rectangle_thickness = 2                    # 矩形线条
        line_thickness = 2                         # 直线线条
        
        # 限制显示数量，但保持真实大小
        max_circles = min(50, len(results['circles']))
        max_rectangles = min(20, len(results['rectangles']))
        max_lines = min(100, len(results['lines']))
        
        # 绘制圆形 - 非常深的绿色，非常粗的线条，保持真实大小
        for circle in results['circles'][:max_circles]:
            center = tuple(circle['center'])
            radius = circle['radius']  # 保持检测到的真实半径
            cv2.circle(vis_image, center, radius, very_enhanced_circle_color, circle_thickness)
        
        # 绘制矩形 - 保持原有样式
        for rect in results['rectangles'][:max_rectangles]:
            bbox = rect['bbox']
            cv2.rectangle(vis_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), 
                         rectangle_color, rectangle_thickness)
        
        # 绘制直线 - 保持原有样式
        for line in results['lines'][:max_lines]:
            start = tuple(line['start'])
            end = tuple(line['end'])
            cv2.line(vis_image, start, end, line_color, line_thickness)
        
        # 保存结果
        cv2.imwrite(output_path, vis_image)
        print(f"✅ 非常增强可视化已保存: {output_path}")
        
        return vis_image
    
    def create_custom_enhanced_visualization(self, results: Dict[str, Any], 
                                           circle_color: tuple = (0, 120, 0),
                                           circle_thickness: int = 3,
                                           output_path: str = "custom_enhanced_pid_visualization.png"):
        """
        创建自定义增强的可视化
        """
        print(f"🎨 创建自定义增强可视化: {output_path}")
        print(f"   绿色颜色: BGR{circle_color}")
        print(f"   圆形线条粗细: {circle_thickness}像素")
        
        # 创建可视化图像
        vis_image = self.image.copy()
        
        # 定义颜色和线条参数
        rectangle_color = (255, 0, 0)  # 蓝色
        line_color = (0, 0, 255)      # 红色
        
        # 限制显示数量，但保持真实大小
        max_circles = min(50, len(results['circles']))
        max_rectangles = min(20, len(results['rectangles']))
        max_lines = min(100, len(results['lines']))
        
        # 绘制圆形 - 自定义颜色和粗细，保持真实大小
        for circle in results['circles'][:max_circles]:
            center = tuple(circle['center'])
            radius = circle['radius']  # 保持检测到的真实半径
            cv2.circle(vis_image, center, radius, circle_color, circle_thickness)
        
        # 绘制矩形 - 保持原有样式
        for rect in results['rectangles'][:max_rectangles]:
            bbox = rect['bbox']
            cv2.rectangle(vis_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), 
                         rectangle_color, 2)
        
        # 绘制直线 - 保持原有样式
        for line in results['lines'][:max_lines]:
            start = tuple(line['start'])
            end = tuple(line['end'])
            cv2.line(vis_image, start, end, line_color, 2)
        
        # 保存结果
        cv2.imwrite(output_path, vis_image)
        print(f"✅ 自定义增强可视化已保存: {output_path}")
        
        return vis_image
    
    def create_white_circle_coverage(self, results: Dict[str, Any], 
                                   output_path: str = "white_circle_coverage.png"):
        """
        创建白色圆形覆盖可视化（完全填充圆形区域）
        """
        print(f"🎨 创建白色圆形覆盖可视化: {output_path}")
        
        # 创建可视化图像
        vis_image = self.image.copy()
        
        # 限制显示数量
        max_circles = min(50, len(results['circles']))
        
        # 绘制白色填充圆形 - 完全覆盖圆形区域
        for circle in results['circles'][:max_circles]:
            center = tuple(circle['center'])
            radius = circle['radius']
            # 使用-1作为thickness参数来填充整个圆形
            cv2.circle(vis_image, center, radius, (255, 255, 255), -1)
        
        # 保存结果
        cv2.imwrite(output_path, vis_image)
        print(f"✅ 白色圆形覆盖可视化已保存: {output_path}")
        
        return vis_image
    
    def create_square_coverage(self, results: Dict[str, Any], 
                              output_path: str = "square_coverage.png"):
        """
        创建外切正方形覆盖可视化（覆盖圆形的外切正方形区域）
        """
        print(f"🎨 创建外切正方形覆盖可视化: {output_path}")
        
        # 创建可视化图像
        vis_image = self.image.copy()
        
        # 限制显示数量
        max_circles = min(50, len(results['circles']))
        
        # 绘制白色填充外切正方形 - 覆盖圆形的外切正方形区域
        for circle in results['circles'][:max_circles]:
            center = circle['center']
            radius = circle['radius']
            
            # 计算外切正方形的四个顶点坐标
            # 圆心坐标 (x, y)，半径 r
            x, y = center[0], center[1]
            
            # 外切正方形的四个顶点（上下左右的最大值）
            left = x - radius      # 左边界
            right = x + radius     # 右边界  
            top = y - radius       # 上边界
            bottom = y + radius    # 下边界
            
            # 绘制白色填充矩形（外切正方形）
            cv2.rectangle(vis_image, 
                         (int(left), int(top)), 
                         (int(right), int(bottom)), 
                         (255, 255, 255), -1)
        
        # 保存结果
        cv2.imwrite(output_path, vis_image)
        print(f"✅ 外切正方形覆盖可视化已保存: {output_path}")
        
        return vis_image
    
    def setup_output_directory(self, task_description: str = "symbol"):
        """
        设置输出目录，包含任务描述和时间戳
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = f"results/{task_description}_{timestamp}"
        
        # 创建目录
        os.makedirs(self.output_dir, exist_ok=True)
        print(f"📁 输出目录已创建: {self.output_dir}")
        
        return self.output_dir
    
    def save_results(self, results: Dict[str, Any], output_path: str = "enhanced_pid_results.json"):
        """
        保存结果
        """
        output_data = {
            'extraction_results': results,
            'metadata': {
                'extraction_method': 'enhanced_cv',
                'total_entities': results['total_entities'],
                'note': 'Enhanced green circle visibility'
            }
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"💾 结果已保存到: {output_path}")

def main():
    """
    主函数
    """
    print("🎯 增强绿色圆形可见性的P&ID实体提取器")
    print("=" * 50)
    
    # 使用高质量图像
    image_path = "high_quality_page_208.png"
    
    if not os.path.exists(image_path):
        print(f"❌ 高质量图像不存在: {image_path}")
        print("请先运行 generate_high_quality_image.py")
        return
    
    # 创建提取器
    extractor = EnhancedPIDExtractor()
    
    # 设置输出目录
    output_dir = extractor.setup_output_directory("enhanced_green_visibility_with_white_coverage_208")
    
    # 提取实体
    results = extractor.extract_all_entities(image_path)
    
    # 创建不同类型的增强可视化
    print(f"\n🎨 创建增强可视化...")
    
    # 1. 增强可视化（深绿色，粗线条）
    extractor.create_enhanced_visualization(
        results, 
        os.path.join(output_dir, "enhanced_pid_visualization.png")
    )
    
    # 2. 非常增强可视化（非常深的绿色，非常粗的线条）
    extractor.create_very_enhanced_visualization(
        results, 
        os.path.join(output_dir, "very_enhanced_pid_visualization.png")
    )
    
    # 3. 自定义增强可视化（可调整参数）
    extractor.create_custom_enhanced_visualization(
        results, 
        circle_color=(0, 120, 0),  # 深绿色
        circle_thickness=3,        # 3像素粗细
        output_path=os.path.join(output_dir, "custom_enhanced_pid_visualization.png")
    )
    
    # 4. 白色圆形覆盖可视化（新增功能）
    extractor.create_white_circle_coverage(
        results,
        os.path.join(output_dir, "white_circle_coverage.png")
    )
    
    # 5. 外切正方形覆盖可视化（新增功能）
    extractor.create_square_coverage(
        results,
        os.path.join(output_dir, "square_coverage.png")
    )
    
    # 保存结果
    extractor.save_results(results, os.path.join(output_dir, "enhanced_pid_results.json"))
    
    print(f"\n🎉 增强可视化完成！")
    print(f"📁 输出目录: {output_dir}")
    print(f"📁 生成的文件:")
    print(f"  • enhanced_pid_visualization.png - 增强可视化（深绿色，3像素）")
    print(f"  • very_enhanced_pid_visualization.png - 非常增强可视化（非常深绿色，4像素）")
    print(f"  • custom_enhanced_pid_visualization.png - 自定义增强可视化")
    print(f"  • white_circle_coverage.png - 白色圆形覆盖可视化（完全填充）")
    print(f"  • square_coverage.png - 外切正方形覆盖可视化（正方形区域）")
    print(f"  • enhanced_pid_results.json - 增强提取结果")
    
    print(f"\n🎨 增强效果:")
    print(f"  • 绿色圆形颜色更深")
    print(f"  • 圆形线条更粗")
    print(f"  • 保持真实圆形大小")
    print(f"  • 提供多种增强级别")
    print(f"  • 新增白色圆形完全覆盖功能")
    print(f"  • 新增外切正方形覆盖功能")

if __name__ == "__main__":
    main()
