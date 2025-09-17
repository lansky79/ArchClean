#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import argparse
from pathlib import Path
import logging

# 确保可以导入archclean模块
sys.path.insert(0, str(Path(__file__).parent.parent))

from archclean.gui.main_window import MainWindow
from archclean.core.image_processor import ImageProcessor

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("ArchClean")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='ArchClean - 档案图像自动化质检工具',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--gui', action='store_true',
                        help='启动图形界面')
    
    parser.add_argument('--input', type=str,
                        help='输入文件或目录路径')
    
    parser.add_argument('--output', type=str,
                        help='输出目录路径')
    
    parser.add_argument('--report', type=str,
                        help='报告保存路径')
    
    # 黑边检测参数
    parser.add_argument('--border-threshold', type=int, default=20,
                        help='黑边检测阈值')
    
    parser.add_argument('--min-border-width', type=int, default=10,
                        help='最小黑边宽度')
    
    # 倾斜检测参数
    parser.add_argument('--skew-angle-threshold', type=float, default=1.0,
                        help='倾斜角度阈值(度)')
    
    parser.add_argument('--hough-threshold', type=int, default=100,
                        help='Hough变换阈值')
    
    # 质量检测参数
    parser.add_argument('--min-dpi', type=int, default=200,
                        help='最小DPI要求')
    
    parser.add_argument('--min-contrast', type=int, default=40,
                        help='最小对比度要求')
    
    parser.add_argument('--min-sharpness', type=int, default=50,
                        help='最小锐度要求')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 如果指定了GUI模式或者没有指定输入路径，启动GUI
    if args.gui or not args.input:
        from PyQt5.QtWidgets import QApplication
        app = QApplication(sys.argv)
        window = MainWindow()
        window.show()
        sys.exit(app.exec_())
    
    # 命令行模式
    else:
        # 配置处理器
        config = {
            "border_threshold": args.border_threshold,
            "min_border_width": args.min_border_width,
            "skew_angle_threshold": args.skew_angle_threshold,
            "hough_threshold": args.hough_threshold,
            "min_dpi": args.min_dpi,
            "min_contrast": args.min_contrast,
            "min_sharpness": args.min_sharpness,
        }
        processor = ImageProcessor(config)
        
        # 检查输入路径是否存在
        input_path = args.input
        if not os.path.exists(input_path):
            logger.error(f"输入路径不存在: {input_path}")
            sys.exit(1)
        
        # 处理单个文件
        if os.path.isfile(input_path):
            logger.info(f"正在处理文件: {input_path}")
            result = processor.process_image(input_path)
            
            if not result["success"]:
                logger.error(f"处理失败: {result.get('error', '未知错误')}")
                sys.exit(1)
            
            # 输出结果
            if result["has_issues"]:
                logger.info(f"检测到质量问题:")
                for issue_type, details in result["quality_issues"].items():
                    if issue_type == "black_borders":
                        borders = details["borders"]
                        logger.info(f"  - 黑边: 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px")
                    elif issue_type == "skew":
                        logger.info(f"  - 倾斜: {details['angle']:.2f}度")
                    elif issue_type == "low_resolution":
                        logger.info(f"  - 低分辨率: {details['dpi']:.1f} DPI")
                    elif issue_type == "low_contrast":
                        logger.info(f"  - 低对比度: {details['value']:.1f}")
                    elif issue_type == "low_sharpness":
                        logger.info(f"  - 低锐度: {details['value']:.1f}")
                
                # 保存修复后的图像
                if args.output and "fixed_image" in result:
                    os.makedirs(args.output, exist_ok=True)
                    output_path = os.path.join(args.output, os.path.basename(input_path))
                    import cv2
                    cv2.imwrite(output_path, result["fixed_image"])
                    logger.info(f"修复后的图像已保存到: {output_path}")
            else:
                logger.info("未检测到质量问题")
        
        # 处理目录
        elif os.path.isdir(input_path):
            logger.info(f"正在批量处理目录: {input_path}")
            result = processor.batch_process(input_path, args.output, args.report)
            
            if not result["success"]:
                logger.error(f"批处理失败: {result.get('error', '未知错误')}")
                sys.exit(1)
            
            # 输出摘要
            summary = result["summary"]
            logger.info(f"处理完成:")
            logger.info(f"  - 总计处理: {summary['total']}个文件")
            logger.info(f"  - 成功处理: {summary['processed']}个文件")
            logger.info(f"  - 存在问题: {summary['with_issues']}个文件 ({100*summary['with_issues']/summary['total']:.1f}%)")
            
            # 输出问题类型统计
            if summary["issues_by_type"]:
                logger.info("问题类型统计:")
                for issue_type, count in summary["issues_by_type"].items():
                    issue_name = {
                        "black_borders": "黑边",
                        "skew": "倾斜",
                        "low_resolution": "低分辨率",
                        "low_contrast": "低对比度",
                        "low_sharpness": "低锐度"
                    }.get(issue_type, issue_type)
                    logger.info(f"  - {issue_name}: {count}个文件 ({100*count/summary['total']:.1f}%)")
            
            # 输出保存路径
            if args.output:
                logger.info(f"修复后的图像已保存到: {args.output}")
            
            if args.report:
                logger.info(f"报告已生成: {args.report}")


if __name__ == "__main__":
    main() 