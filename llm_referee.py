"""
LLM Referee: 使用大语言模型进行最终审核和P&ID识图
支持两种模式：
1. 纯视觉模式：直接让LLM分析图片
2. 增强模式：结合CV+OCR结果，让LLM进行综合分析
"""
import json
import base64
from typing import Dict, List, Optional
from openai import OpenAI

class LLMReferee:
    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1"):
        """
        初始化 LLM Referee
        Args:
            api_key: API密钥
            base_url: API基础URL
        """
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = "gpt-4o"  # 使用支持视觉的模型
    
    def adjudicate(self, fused_results: Dict) -> Dict:
        """
        原有的审核功能：对融合结果进行审核和修正
        Args:
            fused_results: 融合后的检测结果
        Returns:
            审核后的结果
        """
        # 这里可以让LLM检查和修正结果
        # 暂时直接返回
        return fused_results
    
    def analyze_pid_pure(self, image_path: str) -> Dict:
        """
        纯视觉模式：直接让LLM分析P&ID图
        Args:
            image_path: 图片路径
        Returns:
            LLM分析结果
        """
        # 读取图片并转为base64
        with open(image_path, 'rb') as f:
            image_data = f.read()
        image_base64 = base64.b64encode(image_data).decode('utf-8')
        
        prompt = """你是一个专业的P&ID（Piping and Instrumentation Diagram）分析专家。
请仔细分析这张P&ID图，识别并提取以下信息：

1. **仪表设备** (Instruments)：
   - 位置（相对坐标）
   - 标签/编号
   - 类型（压力表、温度计、流量计、液位计等）
   - 功能描述

2. **管道** (Pipelines)：
   - 主要管道路径
   - 管道标识
   - 连接关系

3. **阀门和其他设备**：
   - 类型和位置
   - 标识

4. **文本标注**：
   - 所有可见的文字标签
   - 技术参数

请以JSON格式返回结果，格式如下：
```json
{
  "instruments": [
    {
      "id": "inst_1",
      "label": "标签",
      "type": "类型",
      "description": "描述",
      "approximate_location": "位置描述"
    }
  ],
  "pipelines": [
    {
      "id": "pipe_1",
      "label": "标签",
      "description": "描述",
      "connections": ["连接的设备ID"]
    }
  ],
  "valves": [...],
  "text_annotations": [...],
  "overall_description": "整体描述"
}
```
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_base64}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=4096,
                temperature=0.1
            )
            
            result_text = response.choices[0].message.content
            
            # 尝试解析JSON
            try:
                # 提取JSON内容（如果被包裹在markdown代码块中）
                if '```json' in result_text:
                    json_start = result_text.find('```json') + 7
                    json_end = result_text.find('```', json_start)
                    result_text = result_text[json_start:json_end].strip()
                elif '```' in result_text:
                    json_start = result_text.find('```') + 3
                    json_end = result_text.find('```', json_start)
                    result_text = result_text[json_start:json_end].strip()
                
                result = json.loads(result_text)
                result['_mode'] = 'pure_llm'
                result['_raw_response'] = response.choices[0].message.content
                return result
            except json.JSONDecodeError:
                # 如果解析失败，返回原始文本
                return {
                    '_mode': 'pure_llm',
                    '_raw_response': result_text,
                    'instruments': [],
                    'pipelines': [],
                    'parsing_error': 'Failed to parse JSON'
                }
        
        except Exception as e:
            return {
                '_mode': 'pure_llm',
                'error': str(e),
                'instruments': [],
                'pipelines': []
            }
    
    def analyze_pid_enhanced(self, image_path: str, vision_results: Dict, ocr_results: List[Dict]) -> Dict:
        """
        增强模式：结合CV+OCR结果让LLM分析
        Args:
            image_path: 图片路径
            vision_results: 视觉检测结果
            ocr_results: OCR结果
        Returns:
            LLM综合分析结果
        """
        # 读取图片并转为base64
        with open(image_path, 'rb') as f:
            image_data = f.read()
        image_base64 = base64.b64encode(image_data).decode('utf-8')
        
        # 构建上下文信息
        context = {
            'vision_detection': {
                'total_instruments': len(vision_results.get('instruments', [])),
                'total_pipelines': len(vision_results.get('pipelines', [])),
                'instruments_bboxes': [inst.get('bbox') for inst in vision_results.get('instruments', [])],
                'pipelines_bboxes': [pipe.get('bbox') for pipe in vision_results.get('pipelines', [])]
            },
            'ocr_extraction': {
                'total_texts': len(ocr_results),
                'texts': [
                    {
                        'text': ocr['text'],
                        'bbox': ocr['bbox'],
                        'confidence': ocr.get('confidence', 0)
                    }
                    for ocr in ocr_results[:50]  # 限制数量避免太长
                ]
            }
        }
        
        prompt = f"""你是一个专业的P&ID（Piping and Instrumentation Diagram）分析专家。

我已经使用计算机视觉和OCR对这张P&ID图进行了初步分析，现在需要你结合图片和这些检测结果，给出更准确、完整的分析。

**计算机视觉检测结果：**
```json
{json.dumps(context['vision_detection'], indent=2, ensure_ascii=False)}
```

**OCR文本提取结果：**
```json
{json.dumps(context['ocr_extraction'], indent=2, ensure_ascii=False)}
```

请你：
1. 查看图片，验证和修正上述检测结果
2. 补充遗漏的设备和标注
3. 将文本与相应的设备关联
4. 分析设备之间的连接关系
5. 提供专业的工程解读

请以JSON格式返回完整的P&ID分析结果：
```json
{{
  "instruments": [
    {{
      "id": "唯一标识",
      "label": "标签编号",
      "type": "设备类型",
      "bbox": [x1, y1, x2, y2],
      "description": "功能描述",
      "connections": ["连接的其他设备ID"],
      "specifications": "技术参数"
    }}
  ],
  "pipelines": [
    {{
      "id": "唯一标识",
      "label": "管道标识",
      "type": "管道类型",
      "flow_direction": "流向",
      "connected_instruments": ["连接的仪表ID"],
      "description": "描述"
    }}
  ],
  "valves": [...],
  "overall_analysis": "整体工艺流程分析",
  "quality_assessment": {{
    "cv_detection_accuracy": "对CV检测结果的评价",
    "ocr_accuracy": "对OCR结果的评价",
    "completeness": "完整性评估"
  }}
}}
```
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_base64}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=4096,
                temperature=0.1
            )
            
            result_text = response.choices[0].message.content
            
            # 尝试解析JSON
            try:
                if '```json' in result_text:
                    json_start = result_text.find('```json') + 7
                    json_end = result_text.find('```', json_start)
                    result_text = result_text[json_start:json_end].strip()
                elif '```' in result_text:
                    json_start = result_text.find('```') + 3
                    json_end = result_text.find('```', json_start)
                    result_text = result_text[json_start:json_end].strip()
                
                result = json.loads(result_text)
                result['_mode'] = 'enhanced_llm'
                result['_raw_response'] = response.choices[0].message.content
                result['_cv_context'] = context
                return result
            except json.JSONDecodeError:
                return {
                    '_mode': 'enhanced_llm',
                    '_raw_response': result_text,
                    '_cv_context': context,
                    'instruments': [],
                    'pipelines': [],
                    'parsing_error': 'Failed to parse JSON'
                }
        
        except Exception as e:
            return {
                '_mode': 'enhanced_llm',
                'error': str(e),
                'instruments': [],
                'pipelines': []
            }
