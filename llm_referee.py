"""
LLM Referee - LLM裁判器
使用大语言模型进行结果校验和优化
"""

import json
import base64
from typing import Dict, List, Optional
import requests

class LLMReferee:
    """LLM裁判器，使用大语言模型优化和校验结果"""
    
    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1"):
        """
        初始化LLM裁判器
        
        Args:
            api_key: API密钥
            base_url: API基础URL
        """
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
    
    def adjudicate(self, fused_results: Dict) -> Dict:
        """
        使用LLM校验和优化结果
        
        Args:
            fused_results: 融合后的结果
            
        Returns:
            优化后的结果
        """
        # 如果LLM不可用，直接返回原结果
        try:
            # 构建prompt
            prompt = self._build_prompt(fused_results)
            
            # 调用LLM
            response = self._call_llm(prompt)
            
            # 解析响应
            if response:
                return self._parse_llm_response(response, fused_results)
            else:
                return fused_results
                
        except Exception as e:
            print(f"⚠️ LLM处理失败: {e}，返回原始结果")
            return fused_results
    
    def _build_prompt(self, results: Dict) -> str:
        """构建LLM prompt"""
        prompt = """你是一个专业的P&ID（管道和仪表图）分析专家。请分析以下检测结果，并进行校验和优化。

检测到的实体：
"""
        # 添加实体信息
        for inst in results.get('instruments', []):
            prompt += f"- 仪表: {inst.get('label', 'N/A')}, 位置: {inst.get('bbox', [])}\n"
        
        for pipe in results.get('pipelines', []):
            prompt += f"- 管道: {pipe.get('label', 'N/A')}, 位置: {pipe.get('bbox', [])}\n"
        
        prompt += """
请：
1. 校验检测结果的准确性
2. 补充可能遗漏的实体
3. 优化实体标签和分类
4. 返回JSON格式的结构化结果

返回格式：
{
    "instruments": [...],
    "pipelines": [...],
    "valves": [...],
    "other": [...]
}
"""
        return prompt
    
    def _call_llm(self, prompt: str) -> Optional[str]:
        """调用LLM API"""
        try:
            url = f"{self.base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            data = {
                "model": "gpt-4o",  # 或根据实际情况选择模型
                "messages": [
                    {
                        "role": "system",
                        "content": "你是一个专业的P&ID分析专家，擅长识别和分类管道仪表图中的各种实体。"
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "temperature": 0.3,
                "max_tokens": 2000
            }
            
            response = requests.post(url, headers=headers, json=data, timeout=30)
            response.raise_for_status()
            
            result = response.json()
            return result.get('choices', [{}])[0].get('message', {}).get('content', '')
            
        except Exception as e:
            print(f"⚠️ LLM API调用失败: {e}")
            return None
    
    def _parse_llm_response(self, response: str, original_results: Dict) -> Dict:
        """解析LLM响应"""
        try:
            # 尝试提取JSON
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                llm_result = json.loads(json_match.group())
                # 合并LLM结果和原始结果
                return self._merge_results(original_results, llm_result)
            else:
                return original_results
        except Exception as e:
            print(f"⚠️ 解析LLM响应失败: {e}")
            return original_results
    
    def _merge_results(self, original: Dict, llm: Dict) -> Dict:
        """合并原始结果和LLM结果"""
        # 优先使用LLM的结果，但保留原始结果的bbox等关键信息
        merged = original.copy()
        
        if 'instruments' in llm:
            merged['instruments'] = llm['instruments']
        if 'pipelines' in llm:
            merged['pipelines'] = llm['pipelines']
        if 'valves' in llm:
            merged['valves'] = llm['valves']
        
        return merged
    
    def process_with_image(self, image_path: str, vision_results: Dict, ocr_results: Dict) -> Dict:
        """
        使用图像和多模态结果调用LLM（支持视觉输入的LLM）
        
        Args:
            image_path: 图像路径
            vision_results: 视觉检测结果
            ocr_results: OCR识别结果
            
        Returns:
            LLM处理后的结果
        """
        try:
            # 读取图像并转换为base64
            import cv2
            img = cv2.imread(image_path)
            if img is None:
                from PIL import Image
                pil_img = Image.open(image_path)
                img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            
            _, buffer = cv2.imencode('.png', img)
            image_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # 构建多模态prompt
            prompt = self._build_multimodal_prompt(vision_results, ocr_results)
            
            # 调用支持视觉的LLM API
            url = f"{self.base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            # 构建消息内容
            messages = [
                {
                    "role": "system",
                    "content": "你是一个专业的P&ID（管道和仪表图）分析专家。请分析图像中的P&ID图，识别所有仪表、管道、阀门等实体，并返回结构化的JSON结果。"
                }
            ]
            
            # 根据是否有CV/OCR结果决定prompt内容
            if vision_results.get('detections') or ocr_results.get('texts'):
                # 有CV/OCR结果，使用多模态prompt
                user_content = [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}"
                        }
                    }
                ]
            else:
                # 纯LLM模式，只发送图像
                user_content = [
                    {
                        "type": "text",
                        "text": "请分析这张P&ID图，识别所有仪表、管道、阀门等实体，返回JSON格式：{\"instruments\": [...], \"pipelines\": [...], \"valves\": [...], \"other\": [...]}"
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}"
                        }
                    }
                ]
            
            messages.append({
                "role": "user",
                "content": user_content
            })
            
            data = {
                "model": "gpt-4o",  # 支持视觉的模型
                "messages": messages,
                "temperature": 0.3,
                "max_tokens": 4000
            }
            
            response = requests.post(url, headers=headers, json=data, timeout=60)
            response.raise_for_status()
            
            result = response.json()
            llm_response = result.get('choices', [{}])[0].get('message', {}).get('content', '')
            
            # 解析响应
            return self._parse_llm_response(llm_response, {
                'instruments': [],
                'pipelines': [],
                'valves': [],
                'other': []
            })
            
        except Exception as e:
            print(f"⚠️ 多模态LLM处理失败: {e}")
            return {
                'instruments': [],
                'pipelines': [],
                'valves': [],
                'other': [],
                'error': str(e)
            }
    
    def _build_multimodal_prompt(self, vision_results: Dict, ocr_results: Dict) -> str:
        """构建多模态prompt"""
        prompt = """请分析这张P&ID图，识别所有实体。

以下是CV检测到的实体：
"""
        for det in vision_results.get('detections', [])[:20]:  # 限制数量
            prompt += f"- {det.get('class', 'unknown')}: 位置 {det.get('bbox', [])}, 置信度 {det.get('confidence', 0):.2f}\n"
        
        prompt += "\n以下是OCR识别到的文本：\n"
        for text_info in ocr_results.get('texts', [])[:30]:  # 限制数量
            prompt += f"- {text_info.get('text', '')}: 位置 {text_info.get('bbox', [])}\n"
        
        prompt += """
请结合图像、CV检测结果和OCR文本，识别并分类所有P&ID实体（仪表、管道、阀门等），返回JSON格式：

{
    "instruments": [{"label": "...", "bbox": [x1, y1, x2, y2], "type": "..."}, ...],
    "pipelines": [{"label": "...", "bbox": [x1, y1, x2, y2], "type": "..."}, ...],
    "valves": [{"label": "...", "bbox": [x1, y1, x2, y2], "type": "..."}, ...],
    "other": [{"label": "...", "bbox": [x1, y1, x2, y2], "type": "..."}, ...]
}
"""
        return prompt
