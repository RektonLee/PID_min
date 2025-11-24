"""
运行交互式P&ID查看器的启动脚本
支持配置文件和命令行参数
"""

import json
import os
import sys
import argparse
from datetime import datetime
from interactive_pid_viewer import PIDDataFusion, InteractivePIDViewer


def load_config(config_name: str = "default") -> dict:
    """
    从配置文件加载配置
    """
    config_file = "pid_viewer_config.json"
    
    if not os.path.exists(config_file):
        print(f"⚠️  配置文件不存在: {config_file}")
        return None
    
    with open(config_file, 'r', encoding='utf-8') as f:
        all_configs = json.load(f)
    
    if config_name not in all_configs:
        print(f"⚠️  配置名称 '{config_name}' 不存在")
        print(f"可用配置: {', '.join(all_configs.keys())}")
        return None
    
    return all_configs[config_name]


def validate_paths(image_path: str, ocr_json: str, cv_json: str) -> bool:
    """
    验证文件路径是否存在
    """
    all_valid = True
    
    if not os.path.exists(image_path):
        print(f"❌ 图像文件不存在: {image_path}")
        all_valid = False
    else:
        print(f"✅ 图像文件: {image_path}")
    
    if not os.path.exists(ocr_json):
        print(f"❌ OCR结果文件不存在: {ocr_json}")
        all_valid = False
    else:
        print(f"✅ OCR结果: {ocr_json}")
    
    if not os.path.exists(cv_json):
        print(f"❌ CV结果文件不存在: {cv_json}")
        all_valid = False
    else:
        print(f"✅ CV结果: {cv_json}")
    
    return all_valid


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='Interactive P&ID Viewer')
    parser.add_argument('--config', type=str, default='default',
                       help='Configuration name from pid_viewer_config.json')
    parser.add_argument('--image', type=str, help='Image path (overrides config)')
    parser.add_argument('--ocr', type=str, help='OCR JSON path (overrides config)')
    parser.add_argument('--cv', type=str, help='CV JSON path (overrides config)')
    
    args = parser.parse_args()
    
    print("🎯 Interactive P&ID Viewer - 交互式P&ID查看器")
    print("=" * 60)
    
    # 加载配置
    if args.image and args.ocr and args.cv:
        # 使用命令行参数
        config = {
            'image_path': args.image,
            'ocr_json_path': args.ocr,
            'cv_json_path': args.cv,
            'description': 'Command line arguments'
        }
        print(f"📋 使用命令行参数")
    else:
        # 使用配置文件
        config = load_config(args.config)
        if not config:
            print("\n使用方法:")
            print("  python run_pid_viewer.py --config default")
            print("  python run_pid_viewer.py --image <path> --ocr <path> --cv <path>")
            return
        print(f"📋 使用配置: {args.config}")
        print(f"   {config.get('description', '')}")
    
    print()
    
    # 获取文件路径
    image_path = config['image_path']
    ocr_json_path = config['ocr_json_path']
    cv_json_path = config['cv_json_path']
    
    # 验证路径
    if not validate_paths(image_path, ocr_json_path, cv_json_path):
        print("\n❌ 文件路径验证失败，请检查配置")
        return
    
    print()
    
    try:
        # 创建数据融合器
        fusion = PIDDataFusion()
        
        # 加载数据
        fusion.load_ocr_results(ocr_json_path)
        fusion.load_cv_results(cv_json_path)
        
        # 融合数据
        fused_data = fusion.fuse_data()
        
        # 保存融合结果到输出目录
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = f"pid_viewer_results_{timestamp}"
        os.makedirs(output_dir, exist_ok=True)
        
        output_json = os.path.join(output_dir, "fused_pid_results.json")
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(fused_data, f, ensure_ascii=False, indent=2)
        print(f"\n💾 融合结果已保存: {output_json}")
        print(f"📁 输出目录: {output_dir}")
        
        # 启动交互式查看器
        print("\n🚀 启动交互式查看器...")
        print("提示:")
        print("  • 在图像上点击任意位置查看识别结果")
        print("  • 点击'Show All Entities'按钮显示所有实体")
        print("  • 详细信息会显示在右侧面板\n")
        
        viewer = InteractivePIDViewer(image_path, fused_data)
        viewer.run()
        
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

