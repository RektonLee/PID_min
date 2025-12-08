"""
P&ID LLM Agent - 纯LLM识图Agent
支持多模态输入：原始图片 + CV结果 + OCR结果
"""

import base64
import json
import io
from typing import Dict, Optional, List
from openai import OpenAI
import cv2
import numpy as np
from PIL import Image


class PIDLLMAgent:
    """P&ID识图LLM Agent"""
    
    def __init__(self, api_key: str, base_url: str, model: str = "gpt-4o"):
        """
        初始化LLM Agent
        
        Args:
            api_key: API密钥
            base_url: API基础URL
            model: 使用的模型名称
        """
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.model = model
    
    def encode_image(self, image_path: str) -> str:
        """
        将图像编码为base64字符串
        
        Args:
            image_path: 图像路径
            
        Returns:
            base64编码的字符串
        """
        # 读取图像
        img = cv2.imread(image_path)
        if img is None:
            # 尝试用numpy读取（支持中文路径）
            img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # 转换为RGB（OpenCV使用BGR）
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 编码为PNG格式的base64
        pil_img = Image.fromarray(img_rgb)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='PNG')
        img_bytes = buffer.getvalue()
        
        return base64.b64encode(img_bytes).decode('utf-8')
    
    def format_cv_results(self, cv_results: Dict) -> str:
        """
        格式化CV检测结果为文本描述
        
        Args:
            cv_results: CV检测结果
            
        Returns:
            格式化的文本描述
        """
        description = "=== CV视觉检测结果 ===\n\n"
        
        # 圆形（仪表）
        circles = cv_results.get('circles', [])
        if circles:
            description += f"检测到 {len(circles)} 个圆形（仪表）:\n"
            for i, circle in enumerate(circles[:10]):  # 最多显示10个
                center = circle.get('center', [0, 0])
                radius = circle.get('radius', 0)
                description += f"  {i+1}. 位置: ({center[0]}, {center[1]}), 半径: {radius}px\n"
            if len(circles) > 10:
                description += f"  ... 还有 {len(circles) - 10} 个圆形\n"
            description += "\n"
        
        # 矩形（设备）
        rectangles = cv_results.get('rectangles', [])
        if rectangles:
            description += f"检测到 {len(rectangles)} 个矩形（设备）:\n"
            for i, rect in enumerate(rectangles[:10]):
                bbox = rect.get('bbox', [0, 0, 0, 0])
                description += f"  {i+1}. 边界框: ({bbox[0]}, {bbox[1]}) - ({bbox[2]}, {bbox[3]})\n"
            if len(rectangles) > 10:
                description += f"  ... 还有 {len(rectangles) - 10} 个矩形\n"
            description += "\n"
        
        # 线条（管道）
        lines = cv_results.get('lines', [])
        if lines:
            description += f"检测到 {len(lines)} 条线条（管道）:\n"
            for i, line in enumerate(lines[:10]):
                start = line.get('start', [0, 0])
                end = line.get('end', [0, 0])
                description += f"  {i+1}. 从 ({start[0]}, {start[1]}) 到 ({end[0]}, {end[1]})\n"
            if len(lines) > 10:
                description += f"  ... 还有 {len(lines) - 10} 条线条\n"
            description += "\n"
        
        return description
    
    def format_ocr_results(self, ocr_results: Dict) -> str:
        """
        格式化OCR识别结果为文本描述
        
        Args:
            ocr_results: OCR识别结果
            
        Returns:
            格式化的文本描述
        """
        description = "=== OCR文本识别结果 ===\n\n"
        
        texts = ocr_results.get('texts', [])
        if texts:
            description += f"识别到 {len(texts)} 个文本区域:\n"
            for i, text_info in enumerate(texts[:20]):  # 最多显示20个
                text = text_info.get('text', '')
                confidence = text_info.get('confidence', 0)
                bbox = text_info.get('bbox', [0, 0, 0, 0])
                description += f"  {i+1}. \"{text}\" (置信度: {confidence:.2f}, 位置: ({bbox[0]}, {bbox[1]}) - ({bbox[2]}, {bbox[3]}))\n"
            if len(texts) > 20:
                description += f"  ... 还有 {len(texts) - 20} 个文本\n"
            description += "\n"
        else:
            description += "未识别到文本\n\n"
        
        return description
    
    def analyze_with_llm(self, 
                        image_path: str,
                        cv_results: Optional[Dict] = None,
                        ocr_results: Optional[Dict] = None,
                        use_multimodal: bool = True) -> Dict:
        """
        使用LLM分析P&ID图
        
        Args:
            image_path: 图像路径
            cv_results: CV检测结果（可选）
            ocr_results: OCR识别结果（可选）
            use_multimodal: 是否使用多模态输入（图片+文本）
            
        Returns:
            LLM分析结果
        """
        # 构建提示词
        system_prompt = """你是一个专业的P&ID（管道和仪表流程图）分析专家。你的任务是分析P&ID图纸，识别并提取以下信息：

1. **仪表（Instruments）**: 包括压力表、温度计、流量计等，通常用圆形表示
2. **设备（Equipment）**: 包括泵、阀门、容器等，通常用矩形或其他几何形状表示
3. **管道（Pipelines）**: 连接各个设备和仪表的管道线
4. **文本标签**: 每个仪表、设备和管道通常都有标签或编号
5. **连接关系**: 仪表、设备和管道之间的连接关系

请仔细分析图像，识别所有实体，并提取它们的标签、位置和连接关系。返回结构化的JSON格式结果。"""

        user_prompt = "请分析这张P&ID图纸，识别所有仪表、设备、管道及其标签和连接关系。\n\n"
        
        # 添加CV结果
        if cv_results:
            user_prompt += self.format_cv_results(cv_results)
        
        # 添加OCR结果
        if ocr_results:
            user_prompt += self.format_ocr_results(ocr_results)
        
        user_prompt += "\n请返回JSON格式的分析结果，包含以下字段：\n"
        user_prompt += "- instruments: 仪表列表，每个包含 id, label, position, type\n"
        user_prompt += "- equipments: 设备列表，每个包含 id, label, position, type\n"
        user_prompt += "- pipelines: 管道列表，每个包含 id, label, start, end, type\n"
        user_prompt += "- connections: 连接关系列表，每个包含 source_id, target_id, connection_type\n"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": []}
        ]
        
        # 如果使用多模态，添加图片
        if use_multimodal:
            image_base64 = self.encode_image(image_path)
            messages[1]["content"].append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{image_base64}"
                }
            })
        
        # 添加文本提示
        messages[1]["content"].append({
            "type": "text",
            "text": user_prompt
        })
        
        # 调用LLM
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.3,
                max_tokens=4000
            )
            
            result_text = response.choices[0].message.content
            
            # 尝试解析JSON
            try:
                # 提取JSON部分（如果LLM返回了markdown代码块）
                if "```json" in result_text:
                    json_start = result_text.find("```json") + 7
                    json_end = result_text.find("```", json_start)
                    result_text = result_text[json_start:json_end].strip()
                elif "```" in result_text:
                    json_start = result_text.find("```") + 3
                    json_end = result_text.find("```", json_start)
                    result_text = result_text[json_start:json_end].strip()
                
                result_json = json.loads(result_text)
            except json.JSONDecodeError:
                # 如果解析失败，返回原始文本
                result_json = {
                    "raw_response": result_text,
                    "error": "Failed to parse JSON response"
                }
            
            return {
                "success": True,
                "result": result_json,
                "raw_response": result_text
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "result": {}
            }
