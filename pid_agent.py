"""
P&ID 识图 Agent - 对话式智能助手
用户可以通过对话与 Agent 交互，Agent 会智能调用工具来分析 P&ID 图
"""
import json
from typing import Dict, List, Optional, Any
from openai import OpenAI
from vision_engine import VisionEngine
from ocr_engine import OCREngine
from topology_solver import TopologySolver
from data_fusion import DataFusion
import base64

class PIDAgent:
    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1"):
        """
        初始化 P&ID Agent
        """
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = "gpt-4o"  # 支持 function calling 和 vision
        
        # 初始化工具引擎
        self.vision_engine = VisionEngine(yolov8_model_path=None)
        self.ocr_engine = OCREngine(use_gpu=False)
        self.topology_solver = TopologySolver()
        self.data_fusion = DataFusion()
        
        # 对话历史（按 session_id 存储）
        self.conversations: Dict[str, List[Dict]] = {}
        
        # 当前会话的图片（按 session_id 存储）
        self.session_images: Dict[str, str] = {}
    
    def get_tools_definition(self) -> List[Dict]:
        """
        定义 Agent 可以使用的工具（Function Calling）
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": "analyze_pid_cv_pipeline",
                    "description": "使用传统计算机视觉流程分析P&ID图。速度快，适合标准图纸。包含：目标检测 → OCR文本提取 → 拓扑分析 → 数据融合。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "image_path": {
                                "type": "string",
                                "description": "P&ID图片的路径"
                            }
                        },
                        "required": ["image_path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "analyze_pid_pure_vision",
                    "description": "使用纯视觉大模型直接分析P&ID图。理解能力强，适合复杂或非标准图纸。直接让多模态LLM看图并理解。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "image_path": {
                                "type": "string",
                                "description": "P&ID图片的路径"
                            }
                        },
                        "required": ["image_path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "analyze_pid_enhanced",
                    "description": "使用增强模式分析P&ID图。先用CV+OCR提取信息，再让LLM综合分析。准确度最高，适合关键项目。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "image_path": {
                                "type": "string",
                                "description": "P&ID图片的路径"
                            }
                        },
                        "required": ["image_path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_image_info",
                    "description": "获取当前会话中图片的基本信息（尺寸、格式等）",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "image_path": {
                                "type": "string",
                                "description": "图片路径"
                            }
                        },
                        "required": ["image_path"]
                    }
                }
            }
        ]
    
    def analyze_pid_cv_pipeline(self, image_path: str) -> Dict:
        """
        工具实现：CV Pipeline 分析
        """
        try:
            # 1. Vision 检测
            vision_results = self.vision_engine.process(image_path)
            
            # 2. OCR 提取
            ocr_results = self.ocr_engine.extract_text(image_path)
            
            # 3. Topology 分析
            topology_results = self.topology_solver.build_topology(vision_results, ocr_results)
            
            # 4. Data Fusion
            import cv2
            import numpy as np
            img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            image_size = (img.shape[0], img.shape[1])
            fused_results = self.data_fusion.fuse(topology_results, ocr_results, image_size)
            
            return {
                "success": True,
                "mode": "cv_pipeline",
                "results": fused_results,
                "summary": f"检测到 {len(fused_results.get('instruments', []))} 个仪表设备和 {len(fused_results.get('pipelines', []))} 条管道"
            }
        except Exception as e:
            return {
                "success": False,
                "mode": "cv_pipeline",
                "error": str(e)
            }
    
    def analyze_pid_pure_vision(self, image_path: str) -> Dict:
        """
        工具实现：纯视觉分析
        """
        try:
            with open(image_path, 'rb') as f:
                image_data = f.read()
            image_base64 = base64.b64encode(image_data).decode('utf-8')
            
            prompt = """请分析这张P&ID图，识别所有仪表、管道、阀门等设备，并说明它们的功能和连接关系。
请以结构化的方式描述：
1. 主要设备及其标签
2. 管道系统
3. 控制逻辑
4. 整体工艺流程"""
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{image_base64}"}
                            }
                        ]
                    }
                ],
                temperature=0.1
            )
            
            analysis = response.choices[0].message.content
            
            return {
                "success": True,
                "mode": "pure_vision",
                "analysis": analysis,
                "summary": "已使用纯视觉模型完成P&ID图分析"
            }
        except Exception as e:
            return {
                "success": False,
                "mode": "pure_vision",
                "error": str(e)
            }
    
    def analyze_pid_enhanced(self, image_path: str) -> Dict:
        """
        工具实现：增强模式分析
        """
        try:
            # 1. CV Pipeline 处理
            vision_results = self.vision_engine.process(image_path)
            ocr_results = self.ocr_engine.extract_text(image_path)
            
            # 2. 构建 context
            context = {
                'cv_detected_instruments': len(vision_results.get('instruments', [])),
                'cv_detected_pipelines': len(vision_results.get('pipelines', [])),
                'ocr_texts': [ocr['text'] for ocr in ocr_results[:20]]  # 前20个文本
            }
            
            # 3. LLM 综合分析
            with open(image_path, 'rb') as f:
                image_data = f.read()
            image_base64 = base64.b64encode(image_data).decode('utf-8')
            
            prompt = f"""我已经使用计算机视觉对这张P&ID图进行了初步分析：
- 检测到 {context['cv_detected_instruments']} 个潜在设备
- 检测到 {context['cv_detected_pipelines']} 条潜在管道
- OCR提取的部分文本：{', '.join(context['ocr_texts'][:10])}

请你结合图片和这些信息，给出完整准确的P&ID分析，包括：
1. 验证和修正CV检测结果
2. 识别所有设备的类型、标签和功能
3. 分析管道连接关系
4. 描述整体工艺流程"""
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{image_base64}"}
                            }
                        ]
                    }
                ],
                temperature=0.1
            )
            
            analysis = response.choices[0].message.content
            
            return {
                "success": True,
                "mode": "enhanced",
                "cv_context": context,
                "analysis": analysis,
                "summary": "已使用增强模式（CV + LLM）完成P&ID图分析"
            }
        except Exception as e:
            return {
                "success": False,
                "mode": "enhanced",
                "error": str(e)
            }
    
    def get_image_info(self, image_path: str) -> Dict:
        """
        工具实现：获取图片信息
        """
        try:
            import cv2
            import numpy as np
            import os
            
            img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            
            return {
                "success": True,
                "info": {
                    "path": image_path,
                    "size_mb": round(os.path.getsize(image_path) / 1024 / 1024, 2),
                    "dimensions": f"{img.shape[1]}x{img.shape[0]}",
                    "format": "PNG"
                }
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def chat(self, session_id: str, user_message: str, image_path: Optional[str] = None) -> Dict:
        """
        对话接口：用户发送消息，Agent 智能响应并可能调用工具
        
        Args:
            session_id: 会话ID
            user_message: 用户消息
            image_path: 可选的图片路径
        
        Returns:
            Agent 的响应
        """
        # 初始化会话历史
        if session_id not in self.conversations:
            self.conversations[session_id] = [
                {
                    "role": "system",
                    "content": """你是一个专业的P&ID（管道和仪表图）分析助手。你可以：
1. 回答关于P&ID的问题
2. 使用多种工具分析P&ID图：
   - CV Pipeline：快速分析标准图纸
   - Pure Vision：深度理解复杂图纸
   - Enhanced：最高精度分析
3. 解释工艺流程、设备功能、安全要点等

当用户上传图片后，你可以根据需求选择合适的工具进行分析。如果用户没有明确要求，可以询问他们想要什么类型的分析。"""
                }
            ]
        
        # 保存图片路径（如果有）
        if image_path:
            self.session_images[session_id] = image_path
        
        # 构建用户消息
        user_msg_content = []
        user_msg_content.append({"type": "text", "text": user_message})
        
        # 如果有图片，添加到消息中
        if image_path:
            with open(image_path, 'rb') as f:
                image_data = f.read()
            image_base64 = base64.b64encode(image_data).decode('utf-8')
            user_msg_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image_base64}"}
            })
        
        # 添加用户消息到历史
        self.conversations[session_id].append({
            "role": "user",
            "content": user_msg_content
        })
        
        # 调用 LLM（支持 function calling）
        max_iterations = 5  # 防止无限循环
        iteration = 0
        
        while iteration < max_iterations:
            iteration += 1
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.conversations[session_id],
                tools=self.get_tools_definition(),
                tool_choice="auto",
                temperature=0.7
            )
            
            assistant_message = response.choices[0].message
            
            # 如果没有工具调用，直接返回响应
            if not assistant_message.tool_calls:
                self.conversations[session_id].append({
                    "role": "assistant",
                    "content": assistant_message.content
                })
                
                return {
                    "success": True,
                    "message": assistant_message.content,
                    "tool_calls": []
                }
            
            # 处理工具调用
            tool_calls_info = []
            self.conversations[session_id].append({
                "role": "assistant",
                "content": assistant_message.content,
                "tool_calls": assistant_message.tool_calls
            })
            
            for tool_call in assistant_message.tool_calls:
                function_name = tool_call.function.name
                function_args = json.loads(tool_call.function.arguments)
                
                print(f"🔧 Agent 调用工具: {function_name}")
                print(f"   参数: {function_args}")
                
                # 如果没有提供 image_path，使用当前会话的图片
                if 'image_path' in function_args and not function_args['image_path']:
                    if session_id in self.session_images:
                        function_args['image_path'] = self.session_images[session_id]
                
                # 执行工具
                if function_name == "analyze_pid_cv_pipeline":
                    tool_result = self.analyze_pid_cv_pipeline(**function_args)
                elif function_name == "analyze_pid_pure_vision":
                    tool_result = self.analyze_pid_pure_vision(**function_args)
                elif function_name == "analyze_pid_enhanced":
                    tool_result = self.analyze_pid_enhanced(**function_args)
                elif function_name == "get_image_info":
                    tool_result = self.get_image_info(**function_args)
                else:
                    tool_result = {"success": False, "error": "Unknown tool"}
                
                tool_calls_info.append({
                    "tool": function_name,
                    "args": function_args,
                    "result": tool_result
                })
                
                # 将工具结果添加到对话历史
                self.conversations[session_id].append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(tool_result, ensure_ascii=False)
                })
            
            # 继续循环，让 LLM 基于工具结果生成最终响应
        
        # 如果达到最大迭代次数
        return {
            "success": False,
            "message": "达到最大工具调用次数",
            "tool_calls": tool_calls_info
        }
    
    def get_conversation_history(self, session_id: str) -> List[Dict]:
        """
        获取对话历史
        """
        return self.conversations.get(session_id, [])
    
    def clear_conversation(self, session_id: str):
        """
        清空对话历史
        """
        if session_id in self.conversations:
            del self.conversations[session_id]
        if session_id in self.session_images:
            del self.session_images[session_id]
