#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import os
import sys
import json
from pathlib import Path
from typing import Dict, Any

from archclean.core.image_processor import ImageProcessor


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="档案图像自动化质检工具",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # 子命令
    subparsers = parser.add_subparsers(dest="command", help="子命令")
    
    # 单图像处理子命令
    single_parser = subparsers.add_parser("process", help="处理单个图像")
    single_parser.add_argument("image_path", help="输入图像路径")
    single_parser.add_argument("-o", "--output", help="输出图像路径")
    single_parser.add_argument("--json", action="store_true", help="以JSON格式输出结果")
    
    # 批量处理子命令
    batch_parser = subparsers.add_parser("batch", help="批量处理图像")
    batch_parser.add_argument("input_dir", help="输入目录")
    batch_parser.add_argument("-o", "--output_dir", help="输出目录")
    batch_parser.add_argument("-r", "--report", help="报告输出路径")
    batch_parser.add_argument("--json", action="store_true", help="以JSON格式输出结果摘要")
    
    # 配置参数
    config_group = parser.add_argument_group("配置参数")
    config_group.add_argument("--border_threshold", type=int, help="黑边检测阈值")
    config_group.add_argument("--min_border_width", type=int, help="最小黑边宽度")
    config_group.add_argument("--skew_angle_threshold", type=float, help="倾斜角度阈值(度)")
    config_group.add_argument("--hough_threshold", type=int, help="Hough变换阈值")
    config_group.add_argument("--min_dpi", type=int, help="最小DPI要求")
    config_group.add_argument("--min_contrast", type=int, help="最小对比度")
    config_group.add_argument("--min_sharpness", type=int, help="最小锐度")
    
    args = parser.parse_args()
    
    # 如果没有指定子命令，显示帮助信息
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    return args


def get_config_from_args(args) -> Dict[str, Any]:
    """从命令行参数中提取配置"""
    config = {}
    
    # 添加所有非None的配置参数
    for param in ["border_threshold", "min_border_width", "skew_angle_threshold", 
                 "hough_threshold", "min_dpi", "min_contrast", "min_sharpness"]:
        if hasattr(args, param) and getattr(args, param) is not None:
            config[param] = getattr(args, param)
    
    return config


def process_single_image(args):
    """处理单个图像"""
    # 检查输入文件是否存在
    if not os.path.isfile(args.image_path):
        print(f"错误: 文件不存在 - {args.image_path}")
        sys.exit(1)
    
    # 获取配置
    config = get_config_from_args(args)
    
    # 创建处理器
    processor = ImageProcessor(config)
    
    # 处理图像
    result = processor.process_image(args.image_path)
    
    if not result["success"]:
        print(f"处理失败: {result.get('error', '未知错误')}")
        sys.exit(1)
    
    # 输出结果
    if args.json:
        # 不能直接JSON序列化NumPy数组，所以移除fixed_image
        if "fixed_image" in result:
            del result["fixed_image"]
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"文件: {result['original_info']['filename']}")
        print(f"尺寸: {result['original_info']['size'][0]}x{result['original_info']['size'][1]}")
        
        if result["has_issues"]:
            print("\n检测到以下问题:")
            for issue_type, details in result["quality_issues"].items():
                if issue_type == "black_borders":
                    borders = details["borders"]
                    print(f"  - 黑边: 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px")
                elif issue_type == "skew":
                    print(f"  - 倾斜: {details['angle']:.2f}度")
                elif issue_type == "low_resolution":
                    print(f"  - 低分辨率: {details['dpi']:.1f} DPI (最小要求: {processor.config['min_dpi']})")
                elif issue_type == "low_contrast":
                    print(f"  - 低对比度: {details['value']:.1f} (最小要求: {processor.config['min_contrast']})")
                elif issue_type == "low_sharpness":
                    print(f"  - 低锐度: {details['value']:.1f} (最小要求: {processor.config['min_sharpness']})")
        else:
            print("\n未检测到质量问题")
    
    # 保存修复后的图像
    if args.output and result["has_issues"] and result["fixed_image"] is not None:
        # 确保输出目录存在
        output_dir = os.path.dirname(args.output)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        # 保存图像
        import cv2
        cv2.imwrite(args.output, result["fixed_image"])
        print(f"\n已保存修复后的图像: {args.output}")


def process_batch(args):
    """批量处理图像"""
    # 检查输入目录是否存在
    if not os.path.isdir(args.input_dir):
        print(f"错误: 目录不存在 - {args.input_dir}")
        sys.exit(1)
    
    # 获取配置
    config = get_config_from_args(args)
    
    # 创建处理器
    processor = ImageProcessor(config)
    
    # 批量处理
    result = processor.batch_process(
        args.input_dir,
        output_dir=args.output_dir,
        report_path=args.report
    )
    
    if not result["success"]:
        print(f"批处理失败: {result.get('error', '未知错误')}")
        sys.exit(1)
    
    # 输出结果
    if args.json:
        # 不能直接JSON序列化NumPy数组，所以移除results中的fixed_image
        for item in result["results"]:
            if "fixed_image" in item:
                del item["fixed_image"]
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        summary = result["summary"]
        print(f"总计处理图像: {summary['total']}")
        print(f"成功处理: {summary['processed']}")
        print(f"存在问题: {summary['with_issues']} ({100*summary['with_issues']/summary['total']:.1f}%)")
        
        if summary["issues_by_type"]:
            print("\n问题类型统计:")
            for issue_type, count in summary["issues_by_type"].items():
                if issue_type == "black_borders":
                    print(f"  - 黑边: {count} ({100*count/summary['total']:.1f}%)")
                elif issue_type == "skew":
                    print(f"  - 倾斜: {count} ({100*count/summary['total']:.1f}%)")
                elif issue_type == "low_resolution":
                    print(f"  - 低分辨率: {count} ({100*count/summary['total']:.1f}%)")
                elif issue_type == "low_contrast":
                    print(f"  - 低对比度: {count} ({100*count/summary['total']:.1f}%)")
                elif issue_type == "low_sharpness":
                    print(f"  - 低锐度: {count} ({100*count/summary['total']:.1f}%)")
        
        if args.output_dir:
            print(f"\n已保存修复后的图像到: {args.output_dir}")
        
        if args.report:
            print(f"已生成报告: {args.report}")


def main():
    """主函数"""
    # 解析命令行参数
    args = parse_args()
    
    # 根据子命令调用相应的处理函数
    if args.command == "process":
        process_single_image(args)
    elif args.command == "batch":
        process_batch(args)


if __name__ == "__main__":
    main() 