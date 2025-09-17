#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import cv2
import numpy as np
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union
import json
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("ArchClean")


class ImageProcessor:
    """图像处理器，用于检测和修复图像质量问题"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化图像处理器
        
        Args:
            config: 配置参数，如果为None则使用默认配置
        """
        # 默认配置
        self.config = {
            # 黑边检测配置
            "border_threshold": 20,  # 黑边检测阈值
            "min_border_width": 10,  # 最小黑边宽度
            
            # 倾斜检测配置
            "skew_angle_threshold": 1.0,  # 倾斜角度阈值
            "hough_threshold": 100,  # Hough变换阈值
            
            # 质量检测配置
            "min_dpi": 200,  # 最小DPI要求
            "min_contrast": 40,  # 最小对比度要求
            "min_sharpness": 50,  # 最小锐度要求
        }
        
        # 更新配置
        if config:
            self.config.update(config)
    
    def process_image(self, image_path: str, preview_callback=None) -> Dict[str, Any]:
        """
        处理单个图像
        
        Args:
            image_path: 图像路径
            preview_callback: 预览回调函数，用于在倾斜校正前请求用户确认
            
        Returns:
            处理结果字典
        """
        try:
            # 读取图像
            image = cv2.imread(image_path)
            if image is None:
                return {
                    "success": False,
                    "error": f"无法读取图像: {image_path}"
                }
            
            # 获取原始信息
            height, width = image.shape[:2]
            filename = os.path.basename(image_path)
            
            # 初始化结果
            result = {
                "success": True,
                "original_info": {
                    "path": image_path,
                    "filename": filename,
                    "size": (width, height)
                },
                "has_issues": False,
                "quality_issues": {},
                "fixed_image": None,
                "processing_details": {}  # 添加详细处理信息
            }
            
            # 保存原始图像副本
            processed_image = image.copy()
            
            # 检测黑边
            has_borders, borders, cropped = self.detect_black_borders(processed_image)
            if has_borders:
                result["has_issues"] = True
                result["quality_issues"]["black_borders"] = {
                    "borders": borders
                }
                # 更新图像为裁剪后的图像
                processed_image = cropped
                # 添加处理详情
                result["processing_details"]["black_borders"] = {
                    "borders_removed": borders,
                    "original_size": (width, height),
                    "new_size": cropped.shape[:2][::-1]  # 转换为(width, height)格式
                }
            
            # 检测倾斜
            is_skewed, angle, rotated = self.detect_skew(processed_image)
            
            # 如果有倾斜且提供了预览回调函数，请求用户确认
            user_confirmed = False
            if is_skewed and preview_callback is not None:
                # 准备预览数据
                preview_data = {
                    "original": processed_image,
                    "rotated": rotated,
                    "angle": angle
                }
                # 调用回调函数，获取用户确认结果
                user_confirmed = preview_callback(preview_data)
            
            # 如果有倾斜并且用户确认了校正（或没有预览回调）
            if is_skewed and (user_confirmed or preview_callback is None):
                result["has_issues"] = True
                result["quality_issues"]["skew"] = {
                    "angle": angle
                }
                # 更新图像为校正后的图像
                processed_image = rotated
                # 添加处理详情
                result["processing_details"]["skew_correction"] = {
                    "angle": angle,
                    "user_confirmed": user_confirmed if preview_callback is not None else "自动校正"
                }
            
            # 检测分辨率
            is_low_res, dpi = self.detect_low_resolution(processed_image)
            if is_low_res:
                result["has_issues"] = True
                result["quality_issues"]["low_resolution"] = {
                    "dpi": dpi
                }
                # 添加处理详情
                result["processing_details"]["resolution"] = {
                    "detected_dpi": dpi,
                    "required_dpi": self.config["min_dpi"],
                    "note": "低分辨率问题无法自动修复，建议重新扫描"
                }
            
            # 检测对比度
            is_low_contrast, contrast_value = self.detect_low_contrast(processed_image)
            if is_low_contrast:
                result["has_issues"] = True
                result["quality_issues"]["low_contrast"] = {
                    "value": contrast_value
                }
                
                # 增强对比度
                enhanced_image = self.enhance_contrast(processed_image)
                processed_image = enhanced_image
                
                # 添加处理详情
                result["processing_details"]["contrast"] = {
                    "original_value": contrast_value,
                    "enhanced": True,
                    "method": "自适应直方图均衡化(CLAHE)"
                }
            
            # 检测锐度
            is_blurry, sharpness_value = self.detect_low_sharpness(processed_image)
            if is_blurry:
                result["has_issues"] = True
                result["quality_issues"]["low_sharpness"] = {
                    "value": sharpness_value
                }
                
                # 增强锐度
                sharpened_image = self.enhance_sharpness(processed_image)
                processed_image = sharpened_image
                
                # 添加处理详情
                result["processing_details"]["sharpness"] = {
                    "original_value": sharpness_value,
                    "enhanced": True,
                    "method": "非锐化掩蔽(USM)"
                }
            
            # 如果有任何问题，保存修复后的图像
            if result["has_issues"]:
                result["fixed_image"] = processed_image
            
            return result
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                "success": False,
                "error": str(e)
            }
    
    def batch_process(self, input_dir: str, output_dir: Optional[str] = None,
                     report_path: Optional[str] = None, preview_callback=None) -> Dict[str, Any]:
        """
        批量处理目录中的所有图像
        
        Args:
            input_dir: 输入目录
            output_dir: 输出目录，如果提供则保存修复后的图像
            report_path: 报告保存路径，如果提供则生成HTML报告
            preview_callback: 预览回调函数，用于在倾斜校正前请求用户确认
            
        Returns:
            处理结果字典
        """
        try:
            # 检查输入目录是否存在
            if not os.path.exists(input_dir) or not os.path.isdir(input_dir):
                return {
                    "success": False,
                    "error": f"输入目录不存在或不是目录: {input_dir}"
                }
            
            # 获取所有图像文件
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
            image_files = []
            
            for root, _, files in os.walk(input_dir):
                for file in files:
                    if os.path.splitext(file)[1].lower() in image_extensions:
                        image_files.append(os.path.join(root, file))
            
            if not image_files:
                return {
                    "success": False,
                    "error": f"输入目录中没有支持的图像文件: {input_dir}"
                }
            
            # 初始化结果
            result = {
                "success": True,
                "results": [],
                "summary": {
                    "total": len(image_files),
                    "processed": 0,
                    "with_issues": 0,
                    "issues_by_type": {}
                }
            }
            
            if output_dir:
                result["output_dir"] = output_dir
                # 确保输出目录存在
                os.makedirs(output_dir, exist_ok=True)
            
            if report_path:
                result["report_path"] = report_path
            
            # 处理每个图像
            for image_file in image_files:
                try:
                    # 处理单个图像
                    image_result = self.process_image(image_file, preview_callback=preview_callback)
                    
                    if image_result["success"]:
                        result["results"].append(image_result)
                        result["summary"]["processed"] += 1
                        
                        # 统计问题
                        if image_result["has_issues"]:
                            result["summary"]["with_issues"] += 1
                            
                            # 按类型统计问题
                            for issue_type in image_result["quality_issues"]:
                                if issue_type not in result["summary"]["issues_by_type"]:
                                    result["summary"]["issues_by_type"][issue_type] = 0
                                result["summary"]["issues_by_type"][issue_type] += 1
                            
                            # 如果需要保存修复后的图像
                            if output_dir and image_result["fixed_image"] is not None:
                                # 构建输出路径
                                rel_path = os.path.relpath(image_file, input_dir)
                                output_path = os.path.join(output_dir, rel_path)
                                
                                # 确保输出目录存在
                                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                                
                                # 修改文件名，添加"_fixed"后缀
                                name, ext = os.path.splitext(output_path)
                                output_path = f"{name}_fixed{ext}"
                                
                                # 保存修复后的图像
                                cv2.imwrite(output_path, image_result["fixed_image"])
                                image_result["fixed_path"] = output_path
                
                except Exception as e:
                    # 记录处理单个图像时的错误，但继续处理其他图像
                    logger.error(f"处理图像时出错: {image_file}, 错误: {e}", exc_info=True)
            
            # 生成HTML报告
            if report_path:
                self.generate_report(result, report_path)
            
            return result
            
        except Exception as e:
            logger.error(f"批处理图像时出错: {e}", exc_info=True)
            return {
                "success": False,
                "error": str(e)
            }
    
    def detect_black_borders(self, image: np.ndarray) -> Tuple[bool, List[int], np.ndarray]:
        """
        检测图像中的黑边
        
        Args:
            image: 输入图像
            
        Returns:
            (是否有黑边, [上边宽度, 右边宽度, 下边宽度, 左边宽度], 裁剪后的图像)
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        height, width = gray.shape[:2]
        
        # 检测阈值
        threshold = self.config["border_threshold"]
        min_width = self.config["min_border_width"]
        
        # 检测上边界
        top = 0
        for y in range(height // 4):
            if np.mean(gray[y, :]) > threshold:
                break
            top = y + 1
        
        # 检测下边界
        bottom = 0
        for y in range(height - 1, height - height // 4, -1):
            if np.mean(gray[y, :]) > threshold:
                break
            bottom = height - y
        
        # 检测左边界
        left = 0
        for x in range(width // 4):
            if np.mean(gray[:, x]) > threshold:
                break
            left = x + 1
        
        # 检测右边界
        right = 0
        for x in range(width - 1, width - width // 4, -1):
            if np.mean(gray[:, x]) > threshold:
                break
            right = width - x
        
        # 判断是否有黑边
        borders = [top, right, bottom, left]
        has_borders = any(b >= min_width for b in borders)
        
        # 裁剪图像
        if has_borders:
            cropped = image[top:height-bottom, left:width-right]
        else:
            cropped = image.copy()
        
        return has_borders, borders, cropped
    
    def detect_skew(self, image: np.ndarray) -> Tuple[bool, float, np.ndarray]:
        """
        检测图像倾斜角度
        
        Args:
            image: 输入图像
            
        Returns:
            (是否倾斜, 倾斜角度, 校正后的图像)
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 增强对比度，使边缘更明显
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        
        # 获取图像尺寸
        height, width = gray.shape[:2]
        
        # 二值化，使用自适应阈值
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # 边缘检测
        edges = cv2.Canny(binary, 50, 150, apertureSize=3)
        
        # 膨胀边缘，使线条更明显
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        
        # 霍夫变换检测直线，增加minLineLength和maxLineGap参数
        lines = cv2.HoughLinesP(
            edges, 1, np.pi/180, 
            threshold=self.config["hough_threshold"],
            minLineLength=max(width, height) * 0.15,  # 增加最小线长，至少为图像最大边长的15%
            maxLineGap=10      # 最大间隙
        )
        
        if lines is None or len(lines) == 0:
            return False, 0.0, image.copy()
        
        # 计算倾斜角度，只考虑长线段
        angles = []
        line_lengths = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # 计算线段长度
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            
            # 只考虑长线段
            min_length = max(width, height) * 0.15  # 线段长度至少为图像最大边长的15%
            if length > min_length:
                # 计算角度
                angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                # 将角度规范化到-45到45度范围内
                while angle < -45:
                    angle += 90
                while angle > 45:
                    angle -= 90
                
                # 保存角度和对应的线段长度
                angles.append(angle)
                line_lengths.append(length)
        
        # 如果没有足够的长线段，认为图像没有倾斜
        if len(angles) < 5:  # 至少需要5条长线段
            return False, 0.0, image.copy()
        
        # 将角度和线段长度转换为numpy数组
        angles = np.array(angles)
        line_lengths = np.array(line_lengths)
        
        # 按线段长度加权的角度中位数
        weighted_median_angle = np.average(angles, weights=line_lengths)
        
        # 计算角度的标准差
        std_angle = np.std(angles)
        
        # 如果标准差太大，说明线条方向不一致，可能不是真的倾斜
        if std_angle > 5.0:  # 如果标准差大于5度，认为检测不可靠
            return False, 0.0, image.copy()
        
        # 过滤掉离群值
        filtered_indices = np.abs(angles - weighted_median_angle) < 2 * std_angle
        if np.sum(filtered_indices) == 0:
            return False, 0.0, image.copy()
        
        filtered_angles = angles[filtered_indices]
        filtered_lengths = line_lengths[filtered_indices]
        
        # 重新计算加权中位数
        angle = np.average(filtered_angles, weights=filtered_lengths)
        
        # 判断是否倾斜 - 提高阈值，减少误判
        is_skewed = abs(angle) > self.config["skew_angle_threshold"]
        
        # 如果倾斜角度太小，认为不需要校正
        if abs(angle) < 0.8:  # 提高最小校正角度，小于0.8度的倾斜忽略不计
            return False, angle, image.copy()
        
        # 如果倾斜，进行校正
        if is_skewed:
            # 创建校正后的图像副本
            rotated = image.copy()
            
            # 计算旋转中心
            center = (width // 2, height // 2)
            
            # 创建旋转矩阵
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            
            # 执行旋转
            rotated = cv2.warpAffine(
                image, rotation_matrix, (width, height),
                flags=cv2.INTER_CUBIC, 
                borderMode=cv2.BORDER_REPLICATE
            )
            
            # 校验校正结果 - 检测校正后的图像是否仍有倾斜
            is_still_skewed, new_angle, _ = self.detect_skew_simple(rotated)
            
            # 如果校正后仍然有明显倾斜，或者角度变化不大，说明校正可能是错误的
            if is_still_skewed and abs(new_angle) > 0.5 * abs(angle):
                # 校正失败，返回原图
                return False, angle, image.copy()
            
            return True, angle, rotated
        else:
            return False, angle, image.copy()
    
    def detect_skew_simple(self, image: np.ndarray) -> Tuple[bool, float, np.ndarray]:
        """
        简化版的倾斜检测，用于验证校正结果
        
        Args:
            image: 输入图像
            
        Returns:
            (是否倾斜, 倾斜角度, 校正后的图像)
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 二值化
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # 边缘检测
        edges = cv2.Canny(binary, 50, 150, apertureSize=3)
        
        # 霍夫变换检测直线
        lines = cv2.HoughLines(edges, 1, np.pi/180, self.config["hough_threshold"])
        
        if lines is None or len(lines) == 0:
            return False, 0.0, image.copy()
        
        # 计算倾斜角度
        angles = []
        for line in lines:
            rho, theta = line[0]
            # 只考虑接近水平或垂直的线
            if (abs(theta) < np.pi/4) or (abs(theta - np.pi/2) < np.pi/4):
                angle = theta * 180 / np.pi
                if angle > 45:
                    angle = angle - 90
                angles.append(angle)
        
        if not angles:
            return False, 0.0, image.copy()
        
        # 计算中位数角度
        angle = np.median(angles)
        
        # 判断是否倾斜
        is_skewed = abs(angle) > self.config["skew_angle_threshold"]
        
        return is_skewed, angle, image.copy()
    
    def estimate_dpi(self, image: np.ndarray) -> float:
        """
        估计图像DPI
        
        Args:
            image: 输入图像
            
        Returns:
            估计的DPI值
        """
        # 这里使用一个简单的启发式方法估计DPI
        # 实际应用中可能需要更复杂的算法或元数据
        height, width = image.shape[:2]
        
        # 假设A4纸的物理尺寸为210mm x 297mm
        # 如果图像接近这个比例，可能是扫描的文档
        aspect_ratio = width / height
        a4_ratio = 210 / 297
        
        if 0.9 * a4_ratio <= aspect_ratio <= 1.1 * a4_ratio:
            # 估计DPI = 像素数 / 英寸数
            # A4纸的宽度为8.27英寸
            dpi_estimate = width / 8.27
        else:
            # 否则使用一个默认估计
            # 假设图像宽度为8英寸
            dpi_estimate = width / 8.0
        
        return dpi_estimate
    
    def measure_contrast(self, image: np.ndarray) -> float:
        """
        测量图像对比度
        
        Args:
            image: 输入图像
            
        Returns:
            对比度值(0-100)
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 计算标准差作为对比度的度量
        std_dev = np.std(gray)
        
        # 归一化到0-100范围
        contrast = min(100, max(0, std_dev / 2.55))
        
        return contrast
    
    def measure_sharpness(self, image: np.ndarray) -> float:
        """
        测量图像锐度
        
        Args:
            image: 输入图像
            
        Returns:
            锐度值(0-100)
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 使用拉普拉斯算子计算锐度
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        
        # 计算拉普拉斯结果的方差作为锐度的度量
        sharpness = np.var(laplacian)
        
        # 归一化到0-100范围
        # 这个范围需要根据实际图像调整
        sharpness = min(100, max(0, sharpness / 100))
        
        return sharpness
    
    def generate_report(self, batch_result: Dict[str, Any], report_path: str) -> None:
        """
        生成HTML报告
        
        Args:
            batch_result: 批处理结果
            report_path: 报告保存路径
        """
        summary = batch_result["summary"]
        
        # 创建HTML报告
        html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>ArchClean 图像质检报告</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            line-height: 1.6;
            margin: 0;
            padding: 20px;
            color: #333;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        h1, h2, h3 {{
            color: #2c3e50;
        }}
        .summary {{
            background-color: #f8f9fa;
            border-radius: 5px;
            padding: 15px;
            margin-bottom: 20px;
        }}
        .issues-chart {{
            margin: 20px 0;
            height: 300px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-bottom: 20px;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 8px;
            text-align: left;
        }}
        th {{
            background-color: #f2f2f2;
        }}
        tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}
        .issue {{
            color: #e74c3c;
        }}
        .no-issue {{
            color: #2ecc71;
        }}
        .footer {{
            margin-top: 30px;
            text-align: center;
            font-size: 0.8em;
            color: #7f8c8d;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>ArchClean 图像质检报告</h1>
        <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <div class="summary">
            <h2>摘要</h2>
            <p>总计处理图像: {summary['total']}</p>
            <p>成功处理: {summary['processed']}</p>
            <p>存在问题: {summary['with_issues']} ({100*summary['with_issues']/summary['total']:.1f}%)</p>
        </div>
        
        <h2>问题类型统计</h2>
"""
        
        # 添加问题类型统计
        if summary["issues_by_type"]:
            html += "<table><tr><th>问题类型</th><th>数量</th><th>百分比</th></tr>"
            
            for issue_type, count in summary["issues_by_type"].items():
                issue_name = {
                    "black_borders": "黑边",
                    "skew": "倾斜",
                    "low_resolution": "低分辨率",
                    "low_contrast": "低对比度",
                    "low_sharpness": "低锐度"
                }.get(issue_type, issue_type)
                
                percentage = 100 * count / summary['total']
                html += f"<tr><td>{issue_name}</td><td>{count}</td><td>{percentage:.1f}%</td></tr>"
            
            html += "</table>"
        else:
            html += "<p>未检测到问题</p>"
        
        # 添加详细结果表格
        html += """
        <h2>详细结果</h2>
        <table>
            <tr>
                <th>文件名</th>
                <th>状态</th>
                <th>问题详情</th>
            </tr>
        """
        
        for item_result in batch_result["results"]:
            if not item_result["success"]:
                continue
                
            filename = item_result["original_info"]["filename"]
            status_class = "issue" if item_result["has_issues"] else "no-issue"
            status_text = "存在问题" if item_result["has_issues"] else "正常"
            
            details = ""
            if item_result["has_issues"]:
                for issue_type, issue_details in item_result["quality_issues"].items():
                    if issue_type == "black_borders":
                        borders = issue_details["borders"]
                        details += f"黑边: 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px<br>"
                    elif issue_type == "skew":
                        details += f"倾斜: {issue_details['angle']:.2f}度<br>"
                    elif issue_type == "low_resolution":
                        details += f"低分辨率: {issue_details['dpi']:.1f} DPI<br>"
                    elif issue_type == "low_contrast":
                        details += f"低对比度: {issue_details['value']:.1f}<br>"
                    elif issue_type == "low_sharpness":
                        details += f"低锐度: {issue_details['value']:.1f}<br>"
            else:
                details = "无问题"
            
            html += f"""
            <tr>
                <td>{filename}</td>
                <td class="{status_class}">{status_text}</td>
                <td>{details}</td>
            </tr>
            """
        
        html += """
        </table>
        
        <div class="footer">
            <p>由 ArchClean 生成 - 档案图像自动化质检工具</p>
        </div>
    </div>
</body>
</html>
"""
        
        # 保存HTML报告
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html)
    
    def detect_low_resolution(self, image: np.ndarray) -> Tuple[bool, float]:
        """
        检测图像是否为低分辨率
        
        Args:
            image: 输入图像
            
        Returns:
            (是否为低分辨率, DPI值)
        """
        dpi = self.estimate_dpi(image)
        is_low_res = dpi < self.config["min_dpi"]
        return is_low_res, dpi
    
    def detect_low_contrast(self, image: np.ndarray) -> Tuple[bool, float]:
        """
        检测图像是否为低对比度
        
        Args:
            image: 输入图像
            
        Returns:
            (是否为低对比度, 对比度值)
        """
        contrast_value = self.measure_contrast(image)
        is_low_contrast = contrast_value < self.config["min_contrast"]
        return is_low_contrast, contrast_value
    
    def detect_low_sharpness(self, image: np.ndarray) -> Tuple[bool, float]:
        """
        检测图像是否为低锐度（模糊）
        
        Args:
            image: 输入图像
            
        Returns:
            (是否为低锐度, 锐度值)
        """
        sharpness_value = self.measure_sharpness(image)
        is_blurry = sharpness_value < self.config["min_sharpness"]
        return is_blurry, sharpness_value
    
    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        增强图像对比度
        
        Args:
            image: 输入图像
            
        Returns:
            增强后的图像
        """
        # 转换为Lab颜色空间
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            # 分离通道
            l, a, b = cv2.split(lab)
            
            # 对L通道应用CLAHE
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            # 合并通道
            lab = cv2.merge((l, a, b))
            
            # 转换回BGR
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            # 灰度图像直接应用CLAHE
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(image)
        
        return enhanced
    
    def enhance_sharpness(self, image: np.ndarray) -> np.ndarray:
        """
        增强图像锐度
        
        Args:
            image: 输入图像
            
        Returns:
            增强后的图像
        """
        # 使用非锐化掩蔽(USM)
        blur = cv2.GaussianBlur(image, (0, 0), 3)
        sharpened = cv2.addWeighted(image, 1.5, blur, -0.5, 0)
        
        return sharpened 