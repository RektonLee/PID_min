"""
P&ID连接关系分析脚本
整合文本提取和连接关系分析
"""

import json
import os
import sys
from datetime import datetime
from interactive_pid_viewer import PIDDataFusion
from connection_analyzer import PIDConnectionAnalyzer
from export_all_entities import PIDEntityExporter


def main():
    """
    主函数 - 完整分析流程
    """
    print("🎯 P&ID完整分析流程")
    print("=" * 60)
    
    # 从配置文件读取路径（或使用命令行参数）
    config_file = "pid_viewer_config.json"
    config_name = "default"
    
    if len(sys.argv) > 1:
        config_name = sys.argv[1]
    
    # 加载配置
    if os.path.exists(config_file):
        with open(config_file, 'r', encoding='utf-8') as f:
            all_configs = json.load(f)
        
        if config_name in all_configs:
            config = all_configs[config_name]
            image_path = config['image_path']
            ocr_json = config['ocr_json_path']
            cv_json = config['cv_json_path']
        else:
            print(f"❌ 配置名称 '{config_name}' 不存在")
            print(f"可用配置: {', '.join(all_configs.keys())}")
            return
    else:
        print(f"❌ 配置文件不存在: {config_file}")
        print("请使用 run_pid_viewer.py 先运行一次以创建配置")
        return
    
    # 检查文件是否存在
    for path in [image_path, ocr_json, cv_json]:
        if not os.path.exists(path):
            print(f"❌ 文件不存在: {path}")
            return
    
    print(f"\n📋 使用配置: {config_name}")
    print(f"   图像: {image_path}")
    print(f"   OCR: {ocr_json}")
    print(f"   CV: {cv_json}")
    
    # 创建统一的输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = f"pid_analysis_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n📁 输出目录: {output_dir}")
    
    print("\n" + "=" * 60)
    print("步骤 1/3: 数据融合和文本提取")
    print("=" * 60)
    
    # 1. 数据融合（使用改进的文本提取）
    fusion = PIDDataFusion()
    fusion.load_ocr_results(ocr_json)
    fusion.load_cv_results(cv_json)
    fused_data = fusion.fuse_data()
    
    # 保存融合结果到输出目录
    output_json = os.path.join(output_dir, "fused_pid_results.json")
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(fused_data, f, ensure_ascii=False, indent=2)
    print(f"💾 融合结果已保存: {output_json}")
    
    print("\n" + "=" * 60)
    print("步骤 2/3: 导出所有实体（带改进的标签）")
    print("=" * 60)
    
    # 2. 导出所有实体（带改进的文本组合）- 使用同一个输出目录
    exporter = PIDEntityExporter(image_path, fused_data, output_dir=output_dir)
    report, json_path = exporter.export_to_json()
    
    # 打印摘要
    exporter.print_summary(report)
    
    print("\n" + "=" * 60)
    print("步骤 3/3: 分析连接关系")
    print("=" * 60)
    
    # 3. 分析连接关系（传入图像路径以启用CV连接检测）
    analyzer = PIDConnectionAnalyzer(fused_data, image_path=image_path)
    connections = analyzer.analyze_all_connections()
    
    # 3.1 生成候选连接与 LLM payload，并导出
    candidates = analyzer.generate_candidates(max_targets_per_source=5)
    candidates_path = analyzer.export_candidates(candidates, output_dir)
    payloads = analyzer.build_llm_payloads(candidates, neighbor_hops=1)
    payloads_path = analyzer.export_llm_payloads(payloads, output_dir)

    # 3.2 导出连接关系到同一个输出目录（规则法结果，可与LLM结果对比）
    connection_path = analyzer.export_connections(connections, output_dir=output_dir)
    
    print("\n" + "=" * 60)
    print("✅ 分析完成！")
    print("=" * 60)
    print(f"\n📁 输出目录: {output_dir}")
    print(f"\n📁 生成的文件:")
    print(f"   • {output_json} - 融合后的实体数据")
    print(f"   • {json_path} - 导出的实体信息（带改进标签）")
    print(f"   • {candidates_path} - 候选连接（Rule-First）")
    print(f"   • {payloads_path} - LLM判定输入payload（局部子图）")
    print(f"   • {connection_path} - 规则连接分析结果（基线）")
    
    print(f"\n💡 说明:")
    print(f"   • 圆形（仪表）的标签已优化，优先使用圆圈内的文本")
    print(f"   • 文本已自动组合为 'LHS-11402' 格式")
    print(f"   • 连接关系已基于几何关系分析得出")
    print(f"   • 可在连接关系JSON中查看仪表-设备-管路之间的连接")
    
    print(f"\n📊 统计摘要:")
    stats = report['statistics']
    conn_stats = connections['statistics']
    
    print(f"   仪表总数: {stats['circles']['total']}")
    print(f"   有标签的仪表: {stats['circles']['with_labels']}")
    print(f"   设备总数: {stats['rectangles']['total']}")
    print(f"   管路总数: {stats['lines']['total']}")
    print(f"   仪表-管路连接: {conn_stats['circles_with_connections']}")
    print(f"   设备-管路连接: {conn_stats['rectangles_with_connections']}")
    print(f"   管路-管路连接: {conn_stats['lines_with_connections']}")


if __name__ == "__main__":
    main()

