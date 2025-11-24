"""
交互式P&ID图纸识别查看器
结合OCR文字识别和CV形状识别结果，提供点击查看功能
"""

import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk, messagebox
from typing import List, Dict, Tuple, Any
import os


class PIDDataFusion:
    """
    P&ID识别数据融合器
    将OCR文字识别结果和CV形状识别结果融合
    """
    
    def __init__(self):
        self.ocr_data = None
        self.cv_data = None
        self.fused_data = []
        
    def load_ocr_results(self, ocr_json_path: str):
        """
        加载OCR识别结果
        """
        print(f"📄 加载OCR结果: {ocr_json_path}")
        
        with open(ocr_json_path, 'r', encoding='utf-8') as f:
            self.ocr_data = json.load(f)
        
        # 提取文字和位置信息
        self.ocr_texts = []
        if 'rec_texts' in self.ocr_data and 'dt_polys' in self.ocr_data:
            rec_texts = self.ocr_data['rec_texts']
            dt_polys = self.ocr_data['dt_polys']
            
            for i, (text, poly) in enumerate(zip(rec_texts, dt_polys)):
                # 计算文字框的中心点和边界框
                poly_np = np.array(poly)
                center_x = int(np.mean(poly_np[:, 0]))
                center_y = int(np.mean(poly_np[:, 1]))
                
                min_x = int(np.min(poly_np[:, 0]))
                min_y = int(np.min(poly_np[:, 1]))
                max_x = int(np.max(poly_np[:, 0]))
                max_y = int(np.max(poly_np[:, 1]))
                
                self.ocr_texts.append({
                    'id': f'text_{i}',
                    'text': text,
                    'center': [center_x, center_y],
                    'bbox': [min_x, min_y, max_x, max_y],
                    'polygon': poly
                })
        
        print(f"✅ 加载了 {len(self.ocr_texts)} 个文字识别结果")
        return self.ocr_texts
    
    def load_cv_results(self, cv_json_path: str):
        """
        加载CV识别结果
        """
        print(f"🔍 加载CV识别结果: {cv_json_path}")
        
        with open(cv_json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # 提取extraction_results（如果有的话）
        if 'extraction_results' in data:
            self.cv_data = data['extraction_results']
        else:
            self.cv_data = data
        
        print(f"✅ 加载了CV识别结果:")
        print(f"   - 圆形: {len(self.cv_data.get('circles', []))} 个")
        print(f"   - 矩形: {len(self.cv_data.get('rectangles', []))} 个")
        print(f"   - 线条: {len(self.cv_data.get('lines', []))} 条")
        
        return self.cv_data
    
    def calculate_distance(self, point1: List[int], point2: List[int]) -> float:
        """
        计算两点之间的欧氏距离
        """
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def point_in_bbox(self, point: List[int], bbox: List[int]) -> bool:
        """
        判断点是否在边界框内
        """
        x, y = point
        x1, y1, x2, y2 = bbox
        return x1 <= x <= x2 and y1 <= y <= y2
    
    def text_inside_circle(self, text_center: List[int], text_bbox: List[int],
                          circle_center: List[int], radius: float) -> bool:
        """
        判断文本是否在圆圈内
        如果文本的中心点在圆圈内，或者文本的大部分在圆圈内，则认为文本在圆圈内
        """
        # 方法1：检查文本中心点是否在圆圈内
        distance_from_center = self.calculate_distance(text_center, circle_center)
        if distance_from_center <= radius * 0.8:  # 在圆圈内部区域（留出边距）
            return True
        
        # 方法2：检查文本bbox是否大部分在圆圈内
        # 计算bbox的四个角点到圆心的距离
        x1, y1, x2, y2 = text_bbox
        corners = [
            [x1, y1], [x2, y1], [x1, y2], [x2, y2]
        ]
        
        corners_inside = sum(1 for corner in corners 
                            if self.calculate_distance(corner, circle_center) <= radius)
        
        # 如果至少2个角点在圆圈内，认为文本在圆圈内
        if corners_inside >= 2:
            return True
        
        return False
    
    def find_nearby_texts(self, center: List[int], radius: float, 
                         max_distance_factor: float = 2.5,
                         is_circle: bool = False) -> List[Dict]:
        """
        查找形状附近的文字
        如果是圆形，会区分圆内和圆外的文本，优先返回圆内的文本
        """
        inside_texts = []
        outside_texts = []
        max_distance = radius * max_distance_factor
        
        for text_item in self.ocr_texts:
            distance = self.calculate_distance(center, text_item['center'])
            
            if distance <= max_distance:
                text_info = {
                    'text': text_item['text'],
                    'distance': distance,
                    'center': text_item['center'],
                    'bbox': text_item['bbox'],
                    'inside_circle': False
                }
                
                # 如果是圆形，检查文本是否在圆圈内
                if is_circle:
                    is_inside = self.text_inside_circle(
                        text_item['center'], text_item['bbox'], center, radius
                    )
                    text_info['inside_circle'] = is_inside
                    
                    if is_inside:
                        inside_texts.append(text_info)
                    else:
                        outside_texts.append(text_info)
                else:
                    # 非圆形，直接添加
                    outside_texts.append(text_info)
        
        # 优先返回圆内的文本（按距离排序），然后是圆外的文本
        inside_texts.sort(key=lambda x: x['distance'])
        outside_texts.sort(key=lambda x: x['distance'])
        
        if is_circle:
            return inside_texts + outside_texts
        else:
            return outside_texts
    
    def fuse_data(self):
        """
        融合OCR和CV识别结果
        """
        print("\n🔗 开始融合OCR和CV识别数据...")
        
        self.fused_data = []
        
        # 处理圆形
        if 'circles' in self.cv_data:
            for i, circle in enumerate(self.cv_data['circles']):
                center = circle['center']
                radius = circle['radius']
                
                # 查找附近的文字（区分圆内和圆外）
                nearby_texts = self.find_nearby_texts(center, radius, is_circle=True)
                
                fused_item = {
                    'id': f'circle_{i}',
                    'type': 'circle',
                    'shape': 'instrument',  # 圆形通常表示仪表
                    'center': center,
                    'radius': radius,
                    'bbox': circle['bbox'],
                    'texts': nearby_texts,
                    'label': nearby_texts[0]['text'] if nearby_texts else 'No Label'
                }
                
                self.fused_data.append(fused_item)
        
        # 处理矩形
        if 'rectangles' in self.cv_data:
            for i, rect in enumerate(self.cv_data['rectangles']):
                center = rect['center']
                bbox = rect['bbox']
                
                # 估算半径（用于查找附近文字）
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                radius = max(width, height) / 2
                
                # 查找附近的文字
                nearby_texts = self.find_nearby_texts(center, radius, max_distance_factor=1.8)
                
                fused_item = {
                    'id': f'rectangle_{i}',
                    'type': 'rectangle',
                    'shape': 'equipment',  # 矩形通常表示设备
                    'center': center,
                    'bbox': bbox,
                    'area': rect.get('area', 0),
                    'texts': nearby_texts,
                    'label': nearby_texts[0]['text'] if nearby_texts else 'No Label'
                }
                
                self.fused_data.append(fused_item)
        
        # 处理线条
        if 'lines' in self.cv_data:
            for i, line in enumerate(self.cv_data['lines']):
                center = line['center']
                
                # 查找附近的文字
                nearby_texts = self.find_nearby_texts(center, 50)
                
                fused_item = {
                    'id': f'line_{i}',
                    'type': 'line',
                    'shape': 'pipeline',  # 线条通常表示管线
                    'start': line['start'],
                    'end': line['end'],
                    'center': center,
                    'length': line['length'],
                    'texts': nearby_texts,
                    'label': nearby_texts[0]['text'] if nearby_texts else 'No Label'
                }
                
                self.fused_data.append(fused_item)
        
        print(f"✅ 融合完成，共 {len(self.fused_data)} 个实体")
        return self.fused_data


class InteractivePIDViewer:
    """
    交互式P&ID查看器
    """
    
    def __init__(self, image_path: str, fused_data: List[Dict]):
        self.image_path = image_path
        self.fused_data = fused_data
        self.image = None
        self.display_image = None
        
        # 创建主窗口
        self.root = tk.Tk()
        self.root.title("Interactive P&ID Viewer - 交互式P&ID查看器")
        self.root.geometry("1600x900")
        
        # 设置样式
        style = ttk.Style()
        style.theme_use('clam')
        
        self.setup_ui()
        self.load_and_display_image()
        
    def setup_ui(self):
        """
        设置UI界面
        """
        # 创建主框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 左侧：图像显示区域
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # 图像标题
        title_label = ttk.Label(left_frame, text="Click on the image to view details", 
                               font=('Arial', 12, 'bold'))
        title_label.pack(pady=5)
        
        # 创建matplotlib图形
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        self.fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
        
        # 嵌入到tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=left_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # 绑定点击事件
        self.canvas.mpl_connect('button_press_event', self.on_click)
        
        # 右侧：详细信息显示区域
        right_frame = ttk.Frame(main_frame, width=400)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        
        # 详细信息标题
        info_title = ttk.Label(right_frame, text="Details", 
                              font=('Arial', 12, 'bold'))
        info_title.pack(pady=5)
        
        # 详细信息文本框
        info_frame = ttk.Frame(right_frame)
        info_frame.pack(fill=tk.BOTH, expand=True)
        
        # 添加滚动条
        scrollbar = ttk.Scrollbar(info_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.info_text = tk.Text(info_frame, wrap=tk.WORD, 
                                yscrollcommand=scrollbar.set,
                                font=('Courier New', 10))
        self.info_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.info_text.yview)
        
        # 配置文本标签样式
        self.info_text.tag_config('title', font=('Arial', 11, 'bold'), foreground='blue')
        self.info_text.tag_config('label', font=('Arial', 10, 'bold'))
        self.info_text.tag_config('value', font=('Courier New', 10))
        
        # 底部按钮区域
        button_frame = ttk.Frame(right_frame)
        button_frame.pack(pady=10)
        
        # 切换显示模式按钮
        self.show_all_btn = ttk.Button(button_frame, text="Show All Entities", 
                                       command=self.toggle_show_all)
        self.show_all_btn.pack(side=tk.LEFT, padx=5)
        
        self.show_all = False
        
        # 显示初始信息
        self.show_welcome_info()
    
    def show_welcome_info(self):
        """
        显示欢迎信息
        """
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(tk.END, "Welcome to Interactive P&ID Viewer\n\n", 'title')
        self.info_text.insert(tk.END, "Instructions:\n", 'label')
        self.info_text.insert(tk.END, "• Click anywhere on the image\n")
        self.info_text.insert(tk.END, "• View detected shapes and text\n")
        self.info_text.insert(tk.END, "• Toggle 'Show All Entities' to display all\n\n")
        
        self.info_text.insert(tk.END, "Statistics:\n", 'label')
        
        # 统计信息
        circles = sum(1 for item in self.fused_data if item['type'] == 'circle')
        rectangles = sum(1 for item in self.fused_data if item['type'] == 'rectangle')
        lines = sum(1 for item in self.fused_data if item['type'] == 'line')
        
        self.info_text.insert(tk.END, f"• Circles (Instruments): {circles}\n")
        self.info_text.insert(tk.END, f"• Rectangles (Equipment): {rectangles}\n")
        self.info_text.insert(tk.END, f"• Lines (Pipelines): {lines}\n")
        self.info_text.insert(tk.END, f"• Total Entities: {len(self.fused_data)}\n")
    
    def load_and_display_image(self):
        """
        加载并显示图像
        """
        # 加载图像
        self.image = cv2.imread(self.image_path)
        if self.image is None:
            messagebox.showerror("Error", f"Cannot load image: {self.image_path}")
            return
        
        # 转换颜色
        self.display_image = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        
        # 显示图像
        self.ax.clear()
        self.ax.imshow(self.display_image)
        self.ax.axis('off')
        self.canvas.draw()
    
    def toggle_show_all(self):
        """
        切换显示所有实体
        """
        self.show_all = not self.show_all
        
        if self.show_all:
            self.show_all_btn.config(text="Hide All Entities")
            self.draw_all_entities()
        else:
            self.show_all_btn.config(text="Show All Entities")
            self.load_and_display_image()
    
    def draw_all_entities(self):
        """
        绘制所有实体
        """
        vis_image = self.display_image.copy()
        
        for item in self.fused_data:
            if item['type'] == 'circle':
                center = tuple(item['center'])
                radius = item['radius']
                cv2.circle(vis_image, center, radius, (0, 200, 0), 2)
                
            elif item['type'] == 'rectangle':
                bbox = item['bbox']
                cv2.rectangle(vis_image, (bbox[0], bbox[1]), 
                            (bbox[2], bbox[3]), (0, 0, 255), 2)
                
            elif item['type'] == 'line':
                start = tuple(item['start'])
                end = tuple(item['end'])
                cv2.line(vis_image, start, end, (255, 0, 0), 2)
        
        self.ax.clear()
        self.ax.imshow(vis_image)
        self.ax.axis('off')
        self.canvas.draw()
    
    def find_clicked_entity(self, x: int, y: int) -> Tuple[Dict, float]:
        """
        查找点击位置最近的实体
        """
        min_distance = float('inf')
        closest_entity = None
        
        for item in self.fused_data:
            if item['type'] in ['circle', 'rectangle']:
                center = item['center']
                distance = np.sqrt((x - center[0])**2 + (y - center[1])**2)
                
                # 对于圆形，检查是否在圆内或附近
                if item['type'] == 'circle':
                    if distance <= item['radius'] * 1.5:  # 圆内或附近
                        if distance < min_distance:
                            min_distance = distance
                            closest_entity = item
                
                # 对于矩形，检查是否在矩形内或附近
                elif item['type'] == 'rectangle':
                    bbox = item['bbox']
                    margin = 50
                    if (bbox[0]-margin <= x <= bbox[2]+margin and 
                        bbox[1]-margin <= y <= bbox[3]+margin):
                        if distance < min_distance:
                            min_distance = distance
                            closest_entity = item
                            
            elif item['type'] == 'line':
                # 计算点到线段的距离
                start = np.array(item['start'])
                end = np.array(item['end'])
                point = np.array([x, y])
                
                line_vec = end - start
                point_vec = point - start
                line_len = np.linalg.norm(line_vec)
                
                if line_len > 0:
                    line_unitvec = line_vec / line_len
                    point_vec_scaled = point_vec / line_len
                    t = np.dot(line_unitvec, point_vec_scaled)
                    
                    if 0 <= t <= 1:
                        nearest = start + t * line_vec
                        distance = np.linalg.norm(point - nearest)
                        
                        if distance <= 30 and distance < min_distance:
                            min_distance = distance
                            closest_entity = item
        
        return closest_entity, min_distance
    
    def on_click(self, event):
        """
        处理点击事件
        """
        if event.xdata is None or event.ydata is None:
            return
        
        x, y = int(event.xdata), int(event.ydata)
        print(f"Clicked at: ({x}, {y})")
        
        # 查找最近的实体
        entity, distance = self.find_clicked_entity(x, y)
        
        if entity:
            self.display_entity_info(entity, x, y)
            self.highlight_entity(entity, x, y)
        else:
            self.info_text.delete(1.0, tk.END)
            self.info_text.insert(tk.END, "No entity found nearby\n\n", 'title')
            self.info_text.insert(tk.END, f"Clicked position: ({x}, {y})\n")
    
    def highlight_entity(self, entity: Dict, click_x: int, click_y: int):
        """
        高亮显示选中的实体
        """
        vis_image = self.display_image.copy()
        
        # 绘制选中的实体
        if entity['type'] == 'circle':
            center = tuple(entity['center'])
            radius = entity['radius']
            # 绘制圆形
            cv2.circle(vis_image, center, radius, (255, 0, 0), 3)
            # 绘制中心点
            cv2.circle(vis_image, center, 5, (255, 0, 0), -1)
            
        elif entity['type'] == 'rectangle':
            bbox = entity['bbox']
            cv2.rectangle(vis_image, (bbox[0], bbox[1]), 
                        (bbox[2], bbox[3]), (255, 0, 0), 3)
            # 绘制中心点
            center = tuple(entity['center'])
            cv2.circle(vis_image, center, 5, (255, 0, 0), -1)
            
        elif entity['type'] == 'line':
            start = tuple(entity['start'])
            end = tuple(entity['end'])
            cv2.line(vis_image, start, end, (255, 0, 0), 3)
        
        # 绘制关联的文字区域
        for text_item in entity.get('texts', [])[:3]:  # 只显示前3个
            bbox = text_item['bbox']
            cv2.rectangle(vis_image, (bbox[0], bbox[1]), 
                        (bbox[2], bbox[3]), (0, 255, 0), 2)
        
        # 绘制点击位置
        cv2.circle(vis_image, (click_x, click_y), 8, (0, 255, 255), 2)
        
        self.ax.clear()
        self.ax.imshow(vis_image)
        self.ax.axis('off')
        self.canvas.draw()
    
    def display_entity_info(self, entity: Dict, click_x: int, click_y: int):
        """
        显示实体详细信息
        """
        self.info_text.delete(1.0, tk.END)
        
        # 标题
        self.info_text.insert(tk.END, "Entity Information\n", 'title')
        self.info_text.insert(tk.END, "=" * 40 + "\n\n")
        
        # 基本信息
        self.info_text.insert(tk.END, "Type: ", 'label')
        self.info_text.insert(tk.END, f"{entity['type'].upper()}\n")
        
        self.info_text.insert(tk.END, "Shape: ", 'label')
        self.info_text.insert(tk.END, f"{entity['shape'].upper()}\n")
        
        self.info_text.insert(tk.END, "ID: ", 'label')
        self.info_text.insert(tk.END, f"{entity['id']}\n\n")
        
        # 位置信息
        self.info_text.insert(tk.END, "Position:\n", 'label')
        self.info_text.insert(tk.END, f"  Center: {entity['center']}\n")
        
        if entity['type'] == 'circle':
            self.info_text.insert(tk.END, f"  Radius: {entity['radius']} px\n")
        elif entity['type'] == 'line':
            self.info_text.insert(tk.END, f"  Start: {entity['start']}\n")
            self.info_text.insert(tk.END, f"  End: {entity['end']}\n")
            self.info_text.insert(tk.END, f"  Length: {entity['length']:.1f} px\n")
        
        # 标签和关联文字
        self.info_text.insert(tk.END, "\nLabel: ", 'label')
        self.info_text.insert(tk.END, f"{entity['label']}\n\n")
        
        # 附近的文字
        texts = entity.get('texts', [])
        if texts:
            self.info_text.insert(tk.END, f"Associated Texts ({len(texts)}):\n", 'label')
            for i, text_item in enumerate(texts[:10], 1):  # 最多显示10个
                distance = text_item['distance']
                text = text_item['text']
                self.info_text.insert(tk.END, f"  {i}. \"{text}\" (dist: {distance:.1f}px)\n")
        else:
            self.info_text.insert(tk.END, "Associated Texts: None\n", 'label')
        
        # 点击位置
        self.info_text.insert(tk.END, f"\nClick position: ({click_x}, {click_y})\n")
    
    def run(self):
        """
        运行应用
        """
        self.root.mainloop()


def main():
    """
    主函数
    """
    print("🎯 Interactive P&ID Viewer")
    print("=" * 50)
    
    # 配置文件路径
    # 根据用户提供的路径调整
    image_path = "high_quality_page_113.png"
    ocr_json_path = "output/page_1_1200dpi_res.json"
    cv_json_path = "enhanced_pid_results.json"
    
    # 检查文件是否存在
    if not os.path.exists(image_path):
        print(f"❌ 图像文件不存在: {image_path}")
        print("请确认图像文件路径")
        return
    
    if not os.path.exists(ocr_json_path):
        print(f"❌ OCR结果文件不存在: {ocr_json_path}")
        print("请确认OCR结果文件路径")
        return
    
    if not os.path.exists(cv_json_path):
        print(f"❌ CV识别结果文件不存在: {cv_json_path}")
        print("请确认CV识别结果文件路径")
        return
    
    # 创建数据融合器
    fusion = PIDDataFusion()
    
    # 加载数据
    fusion.load_ocr_results(ocr_json_path)
    fusion.load_cv_results(cv_json_path)
    
    # 融合数据
    fused_data = fusion.fuse_data()
    
    # 保存融合结果
    output_json = "fused_pid_results.json"
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(fused_data, f, ensure_ascii=False, indent=2)
    print(f"\n💾 融合结果已保存: {output_json}")
    
    # 启动交互式查看器
    print("\n🚀 启动交互式查看器...")
    viewer = InteractivePIDViewer(image_path, fused_data)
    viewer.run()


if __name__ == "__main__":
    main()

