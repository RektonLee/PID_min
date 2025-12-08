"""
从PDF生成高质量图像
解决图像模糊和像素丢失问题
"""

import pdfplumber
from PIL import Image, ImageEnhance
import os
import cv2
import numpy as np

def generate_high_quality_pdf_image(pdf_path: str, output_path: str = "high_quality_page_1.png", 
                                  resolution: int = 600, enhance: bool = True):
    """
    从PDF生成高质量图像
    
    Args:
        pdf_path: PDF文件路径
        output_path: 输出图像路径
        resolution: 分辨率DPI (推荐600或更高)
        enhance: 是否进行图像增强
    """
    print(f"🎯 从PDF生成高质量图像")
    print(f"📄 输入PDF: {pdf_path}")
    print(f"🖼️ 输出图像: {output_path}")
    print(f"📐 分辨率: {resolution} DPI")
    
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF文件不存在: {pdf_path}")
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            print(f"✅ PDF文件打开成功")
            print(f"📄 总页数: {len(pdf.pages)}")
            
            # 处理第一页
            page = pdf.pages[0]
            print(f"🔄 处理第1页...")
            
            # 转换为高分辨率图像
            print(f"📐 使用分辨率: {resolution} DPI")
            page_image = page.to_image(resolution=resolution)
            pil_image = page_image.original
            
            print(f"🖼️ 原始图像尺寸: {pil_image.size}")
            print(f"🖼️ 图像模式: {pil_image.mode}")
            
            # 图像增强
            if enhance:
                print(f"✨ 进行图像增强...")
                
                # 转换为RGB
                if pil_image.mode != 'RGB':
                    pil_image = pil_image.convert('RGB')
                
                # 增强对比度
                enhancer = ImageEnhance.Contrast(pil_image)
                pil_image = enhancer.enhance(1.2)  # 增加20%对比度
                
                # 增强锐度
                enhancer = ImageEnhance.Sharpness(pil_image)
                pil_image = enhancer.enhance(1.1)  # 增加10%锐度
                
                print(f"✅ 图像增强完成")
            
            # 保存图像
            pil_image.save(output_path, 'PNG', quality=95)
            print(f"💾 高质量图像已保存: {output_path}")
            
            # 验证图像质量
            verify_image_quality(output_path)
            
            return output_path
            
    except Exception as e:
        print(f"❌ 生成图像时出错: {e}")
        raise

def verify_image_quality(image_path: str):
    """
    验证图像质量
    """
    print(f"\n🔍 验证图像质量: {image_path}")
    
    # 加载图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ 无法加载图像")
        return
    
    h, w = image.shape[:2]
    print(f"📐 图像尺寸: {w} x {h} 像素")
    
    # 计算图像质量指标
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 1. 拉普拉斯方差（锐度指标）
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    print(f"🔍 锐度指标 (拉普拉斯方差): {laplacian_var:.2f}")
    
    # 2. 边缘密度
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / (w * h)
    print(f"📏 边缘密度: {edge_density:.4f}")
    
    # 3. 颜色分布
    unique_colors = len(np.unique(gray))
    print(f"🎨 灰度级数: {unique_colors}")
    
    # 质量评估
    if laplacian_var > 100:
        print(f"✅ 图像锐度: 优秀")
    elif laplacian_var > 50:
        print(f"✅ 图像锐度: 良好")
    else:
        print(f"⚠️ 图像锐度: 一般")
    
    if edge_density > 0.1:
        print(f"✅ 边缘密度: 丰富")
    elif edge_density > 0.05:
        print(f"✅ 边缘密度: 适中")
    else:
        print(f"⚠️ 边缘密度: 较低")

def compare_image_qualities():
    """
    比较不同分辨率的图像质量
    """
    print(f"\n🔍 比较图像质量")
    
    pdf_path = "pdf/02200PE-DW02-0114 Model (1).pdf"
    if not os.path.exists(pdf_path):
        print(f"❌ PDF文件不存在: {pdf_path}")
        return
    
    resolutions = [800]
    
    for resolution in resolutions:
        output_path = f"page_1_{resolution}dpi.png"
        print(f"\n--- 生成 {resolution} DPI 图像 ---")
        
        try:
            generate_high_quality_pdf_image(
                pdf_path, 
                output_path, 
                resolution=resolution, 
                enhance=True
            )
        except Exception as e:
            print(f"❌ 生成 {resolution} DPI 图像失败: {e}")

def create_optimized_extractor():
    """
    创建使用高质量图像的优化提取器
    """
    print(f"\n🎯 创建优化提取器")
    
    # 生成高质量图像
    pdf_path = "pdf/02200PE-DW02-0208 Model (1).pdf"
    high_quality_image = "high_quality_page_1.png"
    
    if not os.path.exists(high_quality_image):
        print(f"🔄 生成高质量图像...")
        generate_high_quality_pdf_image(pdf_path, high_quality_image, resolution=600)
    
    # 创建优化的提取器脚本
    extractor_script = """
# 使用高质量图像的P&ID实体提取器
import cv2
import numpy as np
import json
import os
from simple_pid_extractor import SimplePIDExtractor

def main():
    print("🎯 使用高质量图像的P&ID实体提取")
    print("=" * 50)
    
    # 使用高质量图像
    image_path = "high_quality_page_1.png"
    
    if not os.path.exists(image_path):
        print(f"❌ 高质量图像不存在: {image_path}")
        print("请先运行 generate_high_quality_image.py")
        return
    
    # 创建提取器
    extractor = SimplePIDExtractor()
    
    # 提取实体
    results = extractor.extract_all_entities(image_path)
    
    # 分析模式
    analysis = extractor.analyze_patterns(results)
    
    # 可视化结果
    extractor.visualize_results(results, "high_quality_pid_visualization.png")
    
    # 保存结果
    extractor.save_results(results, analysis, "high_quality_pid_results.json")
    
    print("\\n🎉 高质量图像实体提取完成！")
    print("📄 结果已保存到 high_quality_pid_results.json")
    print("🎨 可视化已保存到 high_quality_pid_visualization.png")

if __name__ == "__main__":
    main()
"""
    
    with open("high_quality_extractor.py", "w", encoding="utf-8") as f:
        f.write(extractor_script)
    
    print(f"✅ 优化提取器已创建: high_quality_extractor.py")

def main():
    """
    主函数
    """
    print("🎯 PDF高质量图像生成器")
    print("=" * 50)
    
    pdf_path = "pdf/02200PE-DW02-0208 Model (1).pdf"
    
    if not os.path.exists(pdf_path):
        print(f"❌ PDF文件不存在: {pdf_path}")
        return
    
    # 1. 生成高质量图像
    print(f"\n1️⃣ 生成高质量图像")
    high_quality_image = "high_quality_page_208.png"
    
    try:
        generate_high_quality_pdf_image(
            pdf_path, 
            high_quality_image, 
            resolution=600,  # 高分辨率
            enhance=True     # 图像增强
        )
    except Exception as e:
        print(f"❌ 生成高质量图像失败: {e}")
        return
    
    # # 2. 比较不同分辨率
    # print(f"\n2️⃣ 比较不同分辨率图像质量")
    # compare_image_qualities()
    
    # 3. 创建优化提取器
    print(f"\n3️⃣ 创建优化提取器")
    create_optimized_extractor()
    
    print(f"\n" + "="*50)
    print(f"🎉 高质量图像生成完成！")
    print(f"📁 生成的文件:")
    print(f"  • high_quality_page_1.png - 600 DPI高质量图像")
    print(f"  • page_1_150dpi.png - 150 DPI图像")
    print(f"  • page_1_300dpi.png - 300 DPI图像")
    print(f"  • page_1_600dpi.png - 600 DPI图像")
    print(f"  • page_1_1200dpi.png - 1200 DPI图像")
    print(f"  • high_quality_extractor.py - 优化提取器")
    
    print(f"\n💡 建议:")
    print(f"  • 使用 high_quality_page_1.png 进行实体提取")
    print(f"  • 运行 python high_quality_extractor.py 进行高质量提取")
    print(f"  • 对比不同分辨率的效果")

def crop_image_by_coordinates(image_path: str, x: int, y: int, width: int, height: int):
    """
    根据坐标裁剪图像
    
    Args:
        image_path: 图像路径
        x: 左上角x坐标
        y: 左上角y坐标
        width: 宽度
        height: 高度
    """
    import cv2
    import numpy as np
    
    # 读取图像
    img = cv2.imread(image_path)
    if img is None:
        from PIL import Image
        pil_img = Image.open(image_path)
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    
    h, w = img.shape[:2]
    
    # 确保坐标在图像范围内
    x = max(0, min(x, w))
    y = max(0, min(y, h))
    width = min(width, w - x)
    height = min(height, h - y)
    
    # 裁剪图像
    cropped = img[y:y+height, x:x+width]
    
    # 保存裁剪后的图像
    cv2.imwrite(image_path, cropped)
    print(f"✅ 图像已裁剪: ({x}, {y}) -> ({x+width}, {y+height})")

if __name__ == "__main__":
    main()
