from paddleocr import PaddleOCR
import cv2
import numpy as np
import os
import json
from PIL import Image, ImageDraw, ImageFont

ocr = PaddleOCR(
    use_doc_orientation_classify=False, 
    use_doc_unwarping=False, 
    use_textline_orientation=False) # 文本检测+文本识别
# ocr = PaddleOCR(use_doc_orientation_classify=True, use_doc_unwarping=True) # 文本图像预处理+文本检测+方向分类+文本识别
# ocr = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False) # 文本检测+文本行方向分类+文本识别
# ocr = PaddleOCR(
#     text_detection_model_name="PP-OCRv5_mobile_det",
#     text_recognition_model_name="PP-OCRv5_mobile_rec",
#     use_doc_orientation_classify=False,
#     use_doc_unwarping=False,
#     use_textline_orientation=False) # 更换 PP-OCRv5_mobile 模型

image_path = "high_quality_page_126.png"
output_dir = "output/126"
os.makedirs(output_dir, exist_ok=True)

result = ocr.predict(image_path)
for res in result:
    res.print()
    res.save_to_json(output_dir)
    
    # 读取原图
    original_img = cv2.imread(image_path)
    if original_img is None:
        # 如果OpenCV读取失败，尝试用PIL读取
        pil_img = Image.open(image_path)
        original_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    
    # 保存原图（不标注）
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    original_output_path = os.path.join(output_dir, f"{base_name}_original.png")
    cv2.imwrite(original_output_path, original_img)
    print(f"✅ 原图已保存: {original_output_path}")
    
    # 创建标注图的副本
    annotated_img = original_img.copy()
    
    # 获取识别结果并绘制标注
    # PaddleOCR结果对象可能包含dt_polys和rec_texts属性
    dt_polys = None
    rec_texts = None
    
    # 尝试直接访问属性
    if hasattr(res, 'dt_polys') and hasattr(res, 'rec_texts'):
        dt_polys = res.dt_polys
        rec_texts = res.rec_texts
    elif hasattr(res, 'rec_boxes') and hasattr(res, 'rec_texts'):
        # 兼容其他可能的属性名
        dt_polys = res.rec_boxes
        rec_texts = res.rec_texts
    else:
        # 尝试从字典或JSON中读取
        json_data = res.to_dict() if hasattr(res, 'to_dict') else {}
        if 'dt_polys' in json_data and 'rec_texts' in json_data:
            dt_polys = json_data['dt_polys']
            rec_texts = json_data['rec_texts']
        elif 'rec_boxes' in json_data and 'rec_texts' in json_data:
            dt_polys = json_data['rec_boxes']
            rec_texts = json_data['rec_texts']
        else:
            # 如果还是找不到，尝试从保存的JSON文件读取
            json_path = os.path.join(output_dir, f"{base_name}_res.json")
            if os.path.exists(json_path):
                with open(json_path, 'r', encoding='utf-8') as f:
                    json_data = json.load(f)
                    dt_polys = json_data.get('dt_polys', [])
                    rec_texts = json_data.get('rec_texts', [])
    
    # 绘制每个识别框和文本
    if dt_polys is not None and rec_texts is not None:
        for i, box in enumerate(dt_polys):
            if len(box) >= 4:
                # box格式是[[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                if isinstance(box[0], (list, tuple)):
                    # 多边形框，转换为整数坐标
                    pts = np.array(box, dtype=np.int32)
                    cv2.polylines(annotated_img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
                    
                    # 计算文本位置（框的左上角）
                    # 找到最小的x和y作为左上角
                    x_coords = [pt[0] for pt in box]
                    y_coords = [pt[1] for pt in box]
                    text_x = int(min(x_coords))
                    text_y = int(min(y_coords)) - 5
                else:
                    # 矩形框 [x1, y1, x2, y2]
                    x1, y1, x2, y2 = [int(b) for b in box[:4]]
                    cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    text_x, text_y = x1, y1 - 5
                
                # 添加文本标注
                if i < len(rec_texts) and rec_texts[i]:
                    text = str(rec_texts[i])
                    # 确保坐标在图像范围内
                    text_y = max(20, text_y)
                    
                    # 绘制文本背景
                    (text_width, text_height), baseline = cv2.getTextSize(
                        text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                    )
                    cv2.rectangle(
                        annotated_img,
                        (text_x, text_y - text_height - 5),
                        (text_x + text_width, text_y + baseline),
                        (0, 255, 0),
                        -1
                    )
                    # 绘制文本
                    cv2.putText(
                        annotated_img,
                        text,
                        (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 0),
                        1
                    )
    
    # 保存标注图
    annotated_output_path = os.path.join(output_dir, f"{base_name}_ocr_annotated.png")
    cv2.imwrite(annotated_output_path, annotated_img)
    print(f"✅ 标注图已保存: {annotated_output_path}")