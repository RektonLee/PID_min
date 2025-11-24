"""
批量导出所有P&ID实体识别结果
生成JSON报告和完整标注图像
"""

import json
import cv2
import numpy as np
from typing import List, Dict
from datetime import datetime
import os
from interactive_pid_viewer import PIDDataFusion


class PIDEntityExporter:
    """
    P&ID实体批量导出器
    """
    
    def __init__(self, image_path: str, fused_data: List[Dict], output_dir: str = None):
        self.image_path = image_path
        self.fused_data = fused_data
        self.image = cv2.imread(image_path)
        
        # 设置输出目录
        if output_dir is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.output_dir = f"pid_entities_export_{timestamp}"
        else:
            self.output_dir = output_dir
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        print(f"📁 输出目录: {self.output_dir}")
        
    def combine_texts(self, texts: List[Dict]) -> str:
        """
        智能组合多个文字形成完整标签
        优先使用圆圈内的文本
        例如：["LHS", "11402"] -> "LHS-11402"
        例如：["PG", "11303"] -> "PG-11303"
        """
        if not texts:
            return "No Label"
        
        # 分离圆圈内和圆圈外的文本
        inside_texts = [t for t in texts if t.get('inside_circle', False)]
        outside_texts = [t for t in texts if not t.get('inside_circle', False)]
        
        # 优先使用圆圈内的文本，如果没有则使用圆圈外的文本
        priority_texts = inside_texts if inside_texts else outside_texts
        
        # 提取文字内容（按距离排序，最近的优先）
        text_items = [t['text'].strip() for t in priority_texts[:5] if t['text'].strip()]
        
        # 如果只有一个文字，直接返回
        if len(text_items) == 1:
            return text_items[0]
        
        if len(text_items) == 0:
            return "No Label"
        
        # 智能组合规则 - 识别仪表标签格式
        # 标准格式: [字母类型]-[数字] 如 TI-11303, PG-11305, LHS-11402
        
        letters = []  # 字母部分（仪表类型或标识符）
        numbers = []  # 数字部分（编号）
        others = []   # 其他部分
        
        for text in text_items:
            # 判断是否主要是字母（允许包含常见分隔符）
            cleaned_text = text.replace('-', '').replace('/', '').replace('_', '')
            if cleaned_text.isalpha() and len(cleaned_text) >= 2:
                letters.append(text)
            # 判断是否主要是数字
            elif cleaned_text.isdigit() and len(cleaned_text) >= 3:  # 至少3位数字才认为是编号
                numbers.append(text)
            else:
                # 检查是否是混合格式，如"LHS-11402"已经包含分隔符
                if '-' in text or '_' in text:
                    parts = text.replace('_', '-').split('-')
                    if len(parts) == 2:
                        if parts[0].isalpha() and parts[1].isdigit():
                            # 已经是正确格式，直接返回
                            return text
                others.append(text)
        
        # 构建仪表标签: TYPE-NUMBER
        if letters and numbers:
            # 取最短的字母部分作为类型（通常是TI、PI、FT、LHS等2-4个字母）
            instrument_type = min(letters, key=len) if len(letters) > 1 else letters[0]
            # 取最长的数字部分作为编号
            instrument_number = max(numbers, key=len) if len(numbers) > 1 else numbers[0]
            
            result = f"{instrument_type}-{instrument_number}"
            
            # 如果还有其他有意义的文字（但不在圆圈内的），添加在后面
            if others and len(others[0]) > 1 and not priority_texts[0].get('inside_circle', False):
                result += f" ({others[0]})"
            
            return result
        
        # 如果有字母但没有数字，尝试从others中提取数字
        if letters and others:
            for other in others:
                # 尝试提取数字部分
                import re
                numbers_in_other = re.findall(r'\d+', other)
                if numbers_in_other:
                    instrument_type = min(letters, key=len) if len(letters) > 1 else letters[0]
                    instrument_number = max(numbers_in_other, key=len)
                    return f"{instrument_type}-{instrument_number}"
        
        # 如果没有明确的字母-数字组合，返回前几个文字（用"-"连接）
        if len(text_items) == 2:
            return f"{text_items[0]}-{text_items[1]}"
        elif len(text_items) > 2:
            return f"{text_items[0]}-{text_items[1]}"
        else:
            return text_items[0]
    
    def export_circles(self) -> List[Dict]:
        """
        导出所有圆形（仪表）
        """
        circles_export = []
        
        for item in self.fused_data:
            if item['type'] == 'circle':
                # 组合文字形成完整标签
                combined_label = self.combine_texts(item.get('texts', []))
                
                # 分离圆圈内和圆圈外的文本
                texts = item.get('texts', [])
                inside_texts = [t for t in texts if t.get('inside_circle', False)]
                outside_texts = [t for t in texts if not t.get('inside_circle', False)]
                
                circle_info = {
                    'id': item['id'],
                    'type': 'CIRCLE',
                    'shape': 'INSTRUMENT',
                    'position': {
                        'center': item['center'],
                        'radius': item['radius']
                    },
                    'label': combined_label,
                    'texts_inside_circle': [
                        {
                            'text': t['text'],
                            'distance': round(t['distance'], 2)
                        }
                        for t in inside_texts[:10]
                    ],
                    'texts_outside_circle': [
                        {
                            'text': t['text'],
                            'distance': round(t['distance'], 2)
                        }
                        for t in outside_texts[:10]
                    ],
                    'associated_texts': [
                        {
                            'text': t['text'],
                            'distance': round(t['distance'], 2),
                            'inside_circle': t.get('inside_circle', False)
                        }
                        for t in texts[:10]  # 最多10个
                    ],
                    'text_count': len(texts),
                    'texts_inside_count': len(inside_texts),
                    'texts_outside_count': len(outside_texts)
                }
                
                circles_export.append(circle_info)
        
        return circles_export
    
    def export_rectangles(self) -> List[Dict]:
        """
        导出所有矩形（设备）
        """
        rectangles_export = []
        
        for item in self.fused_data:
            if item['type'] == 'rectangle':
                combined_label = self.combine_texts(item.get('texts', []))
                
                rect_info = {
                    'id': item['id'],
                    'type': 'RECTANGLE',
                    'shape': 'EQUIPMENT',
                    'position': {
                        'center': item['center'],
                        'bbox': item['bbox'],
                        'area': item.get('area', 0)
                    },
                    'label': combined_label,
                    'associated_texts': [
                        {
                            'text': t['text'],
                            'distance': round(t['distance'], 2)
                        }
                        for t in item.get('texts', [])[:10]
                    ],
                    'text_count': len(item.get('texts', []))
                }
                
                rectangles_export.append(rect_info)
        
        return rectangles_export
    
    def export_lines(self) -> List[Dict]:
        """
        导出所有线条（管线）
        """
        lines_export = []
        
        for item in self.fused_data:
            if item['type'] == 'line':
                combined_label = self.combine_texts(item.get('texts', []))
                
                line_info = {
                    'id': item['id'],
                    'type': 'LINE',
                    'shape': 'PIPELINE',
                    'position': {
                        'start': item['start'],
                        'end': item['end'],
                        'center': item['center'],
                        'length': round(item['length'], 2)
                    },
                    'label': combined_label,
                    'associated_texts': [
                        {
                            'text': t['text'],
                            'distance': round(t['distance'], 2)
                        }
                        for t in item.get('texts', [])[:10]
                    ],
                    'text_count': len(item.get('texts', []))
                }
                
                lines_export.append(line_info)
        
        return lines_export
    
    def export_to_json(self, output_path: str = None):
        """
        导出所有实体为JSON格式
        """
        # 导出各类实体
        circles = self.export_circles()
        rectangles = self.export_rectangles()
        lines = self.export_lines()
        
        # 统计信息
        circles_with_labels = sum(1 for c in circles if c['label'] != 'No Label')
        rectangles_with_labels = sum(1 for r in rectangles if r['label'] != 'No Label')
        lines_with_labels = sum(1 for l in lines if l['label'] != 'No Label')
        
        # 构建完整报告
        report = {
            'metadata': {
                'image_path': self.image_path,
                'export_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'total_entities': len(self.fused_data)
            },
            'statistics': {
                'circles': {
                    'total': len(circles),
                    'with_labels': circles_with_labels,
                    'label_rate': f"{circles_with_labels/len(circles)*100:.1f}%" if circles else "0%"
                },
                'rectangles': {
                    'total': len(rectangles),
                    'with_labels': rectangles_with_labels,
                    'label_rate': f"{rectangles_with_labels/len(rectangles)*100:.1f}%" if rectangles else "0%"
                },
                'lines': {
                    'total': len(lines),
                    'with_labels': lines_with_labels,
                    'label_rate': f"{lines_with_labels/len(lines)*100:.1f}%" if lines else "0%"
                }
            },
            'entities': {
                'circles': circles,
                'rectangles': rectangles,
                'lines': lines
            }
        }
        
        # 保存JSON到输出目录
        if output_path is None:
            output_path = os.path.join(self.output_dir, "pid_entities_export.json")
        else:
            # 如果提供了相对路径，也放到输出目录
            if not os.path.isabs(output_path):
                output_path = os.path.join(self.output_dir, output_path)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print(f"📄 JSON报告已导出: {output_path}")
        return report, output_path
    
    def create_annotated_image(self, output_path: str = None, 
                              show_labels: bool = True,
                              show_circles: bool = True,
                              show_rectangles: bool = True,
                              show_lines: bool = False):
        """
        创建标注了所有实体的图像
        """
        if self.image is None:
            print("❌ 无法加载图像")
            return None
        
        # 创建副本
        annotated = self.image.copy()
        
        # 定义颜色
        circle_color = (0, 200, 0)      # 绿色
        rectangle_color = (255, 0, 0)   # 蓝色
        line_color = (0, 0, 255)        # 红色
        text_color = (0, 255, 255)      # 黄色
        
        # 绘制线条（先画，在最底层）
        if show_lines:
            for item in self.fused_data:
                if item['type'] == 'line':
                    start = tuple(item['start'])
                    end = tuple(item['end'])
                    cv2.line(annotated, start, end, line_color, 2)
        
        # 绘制矩形
        if show_rectangles:
            for item in self.fused_data:
                if item['type'] == 'rectangle':
                    bbox = item['bbox']
                    cv2.rectangle(annotated, (bbox[0], bbox[1]), 
                                (bbox[2], bbox[3]), rectangle_color, 3)
                    
                    # 绘制标签
                    if show_labels:
                        label = self.combine_texts(item.get('texts', []))
                        if label != 'No Label':
                            center = tuple(item['center'])
                            cv2.putText(annotated, label, 
                                      (center[0] - 50, center[1] - 10),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, 
                                      text_color, 2)
        
        # 绘制圆形
        if show_circles:
            for item in self.fused_data:
                if item['type'] == 'circle':
                    center = tuple(item['center'])
                    radius = item['radius']
                    
                    # 绘制圆形
                    cv2.circle(annotated, center, radius, circle_color, 3)
                    
                    # 绘制标签
                    if show_labels:
                        label = self.combine_texts(item.get('texts', []))
                        if label != 'No Label':
                            # 标签显示在圆形下方
                            label_pos = (center[0] - 40, center[1] + radius + 25)
                            
                            # 绘制背景矩形（提高可读性）
                            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 
                                                       0.6, 2)[0]
                            cv2.rectangle(annotated, 
                                        (label_pos[0] - 5, label_pos[1] - text_size[1] - 5),
                                        (label_pos[0] + text_size[0] + 5, label_pos[1] + 5),
                                        (255, 255, 255), -1)
                            
                            # 绘制文字
                            cv2.putText(annotated, label, label_pos,
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                                      circle_color, 2)
        
        # 保存图像到输出目录
        if output_path is None:
            output_path = os.path.join(self.output_dir, "pid_annotated.png")
        else:
            # 如果提供了相对路径，也放到输出目录
            if not os.path.isabs(output_path):
                output_path = os.path.join(self.output_dir, output_path)
        
        cv2.imwrite(output_path, annotated)
        print(f"🎨 标注图像已保存: {output_path}")
        
        return annotated, output_path
    
    def print_summary(self, report: Dict):
        """
        打印导出摘要
        """
        print("\n" + "=" * 60)
        print("📊 P&ID实体识别摘要")
        print("=" * 60)
        
        stats = report['statistics']
        
        print(f"\n🔵 圆形 (仪表):")
        print(f"   总数: {stats['circles']['total']}")
        print(f"   有标签: {stats['circles']['with_labels']}")
        print(f"   标签率: {stats['circles']['label_rate']}")
        
        print(f"\n🔶 矩形 (设备):")
        print(f"   总数: {stats['rectangles']['total']}")
        print(f"   有标签: {stats['rectangles']['with_labels']}")
        print(f"   标签率: {stats['rectangles']['label_rate']}")
        
        print(f"\n➖ 线条 (管线):")
        print(f"   总数: {stats['lines']['total']}")
        print(f"   有标签: {stats['lines']['with_labels']}")
        print(f"   标签率: {stats['lines']['label_rate']}")
        
        # 显示一些示例
        print(f"\n📝 圆形示例（前10个）:")
        circles = report['entities']['circles']
        for i, circle in enumerate(circles[:10], 1):
            print(f"   {i}. {circle['label']} @ {circle['position']['center']}")
        
        if len(circles) > 10:
            print(f"   ... 还有 {len(circles) - 10} 个")


def main():
    """
    主函数
    """
    print("🎯 P&ID实体批量导出工具")
    print("=" * 60)
    
    # 配置路径
    image_path = "high_quality_page_114.png"
    ocr_json = "output/114/high_quality_page_114_res.json"
    cv_json = "results\enhanced_green_visibility_with_white_coverage_114_20251028_183823\enhanced_pid_results.json"
    
    # 检查文件
    for path in [image_path, ocr_json, cv_json]:
        if not os.path.exists(path):
            print(f"❌ 文件不存在: {path}")
            return
    
    print("\n1️⃣ 加载和融合数据...")
    
    # 创建融合器
    fusion = PIDDataFusion()
    fusion.load_ocr_results(ocr_json)
    fusion.load_cv_results(cv_json)
    fused_data = fusion.fuse_data()
    
    print("\n2️⃣ 导出JSON报告...")
    
    # 创建导出器
    exporter = PIDEntityExporter(image_path, fused_data)
    
    # 导出JSON
    report, json_path = exporter.export_to_json()
    
    print("\n3️⃣ 生成标注图像...")
    
    # 创建标注图像
    annotated, img_path = exporter.create_annotated_image(
        show_labels=True,
        show_circles=True,
        show_rectangles=True,
        show_lines=False  # 线条太多，默认不显示
    )
    
    print("\n4️⃣ 打印摘要...")
    exporter.print_summary(report)
    
    print("\n" + "=" * 60)
    print("✅ 导出完成！")
    print("=" * 60)
    print(f"\n📁 生成的文件:")
    print(f"   • {json_path} - JSON报告")
    print(f"   • {img_path} - 标注图像")
    print(f"\n💡 提示:")
    print(f"   • JSON文件包含所有实体的详细信息")
    print(f"   • 图像中绿色圆形表示仪表，蓝色矩形表示设备")
    print(f"   • 标签自动组合了相邻的文字（如PG-11303）")


if __name__ == "__main__":
    main()


