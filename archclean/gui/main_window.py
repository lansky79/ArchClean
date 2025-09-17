#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
from pathlib import Path
import threading
import time
from typing import List, Dict, Any, Optional
import cv2
import csv
import datetime
import platform
import subprocess
import json  # 添加json模块导入
import traceback  # 添加traceback模块导入
import logging  # 添加logging模块导入

from PyQt5.QtWidgets import (
    QMainWindow, QApplication, QWidget, QVBoxLayout, QHBoxLayout, 
    QPushButton, QLabel, QFileDialog, QProgressBar, QTabWidget,
    QTreeWidget, QTreeWidgetItem, QSplitter, QMessageBox,
    QGroupBox, QFormLayout, QSpinBox, QDoubleSpinBox, QCheckBox,
    QTextEdit, QScrollArea, QMenu, QAction, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QDialog, QGridLayout, QProgressDialog,
    QComboBox, QRadioButton, QButtonGroup, QDateEdit, QLineEdit
)
from PyQt5.QtCore import Qt, QSize, pyqtSignal, pyqtSlot, QThread, QTimer
from PyQt5.QtGui import QPixmap, QImage, QIcon, QTextDocument, QFont
from PyQt5.QtPrintSupport import QPrinter, QPrintDialog, QPrintPreviewDialog

# 添加父目录到sys.path，确保可以导入archclean模块
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from archclean.core.image_processor import ImageProcessor


class Logger:
    """操作日志记录器"""
    
    def __init__(self, log_file="operation_log.txt"):
        """
        初始化日志记录器
        
        Args:
            log_file: 日志文件路径
        """
        self.log_file = log_file
        
        # 配置日志记录器
        self.logger = logging.getLogger("ArchClean")
        self.logger.setLevel(logging.INFO)
        
        # 创建文件处理器
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        
        # 创建控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # 创建格式化器
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # 添加处理器
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def info(self, message):
        """记录信息级别的日志"""
        self.logger.info(message)
    
    def warning(self, message):
        """记录警告级别的日志"""
        self.logger.warning(message)
    
    def error(self, message):
        """记录错误级别的日志"""
        self.logger.error(message)
    
    def critical(self, message):
        """记录严重错误级别的日志"""
        self.logger.critical(message)
    
    def get_logs(self, n=100):
        """
        获取最近的n条日志
        
        Args:
            n: 获取的日志条数
            
        Returns:
            list: 日志条目列表
        """
        logs = []
        try:
            with open(self.log_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                logs = lines[-n:] if len(lines) > n else lines
        except Exception as e:
            self.error(f"读取日志文件时出错: {str(e)}")
        
        return logs


class ProcessingThread(QThread):
    """处理图像的后台线程"""
    
    # 信号定义
    progress_updated = pyqtSignal(int, int)  # 当前处理数量, 总数
    processing_finished = pyqtSignal(dict)  # 处理结果
    error_occurred = pyqtSignal(str)  # 错误信息
    preview_requested = pyqtSignal(dict, int)  # 预览请求信号，参数为预览数据和图像ID
    batch_progress_signal = pyqtSignal(int, int, str, bool, bool)  # 当前进度, 总数, 文件名, 是否有问题, 是否已修复
    
    def __init__(self, processor: ImageProcessor, mode: str, 
                 input_path: str, output_dir: Optional[str] = None, 
                 report_path: Optional[str] = None, preview_enabled: bool = False):
        """
        初始化处理线程
        
        Args:
            processor: 图像处理器
            mode: 处理模式，'single'或'batch'
            input_path: 输入文件或目录路径
            output_dir: 输出目录
            report_path: 报告保存路径
            preview_enabled: 是否启用预览
        """
        super().__init__()
        self.processor = processor
        self.mode = mode
        self.input_path = input_path
        self.output_dir = output_dir
        self.report_path = report_path
        self.preview_enabled = preview_enabled
        self.is_running = True
        self.preview_results = {}  # 存储预览确认结果
        self.preview_event = threading.Event()  # 用于线程同步
    
    def run(self):
        """线程执行函数"""
        try:
            if self.mode == 'single':
                # 处理单个图像，使用自定义的预览回调
                result = self.processor.process_image(
                    self.input_path,
                    preview_callback=self.request_preview if self.preview_enabled else None
                )
                
                # 保存修复后的图像
                if result["success"] and result["has_issues"] and result["fixed_image"] is not None and self.output_dir:
                    # 修改输出文件名，添加"_fixed"后缀，避免覆盖原图
                    basename = os.path.basename(self.input_path)
                    name, ext = os.path.splitext(basename)
                    output_filename = f"{name}_fixed{ext}"
                    output_path = os.path.join(self.output_dir, output_filename)
                    
                    import cv2
                    cv2.imwrite(output_path, result["fixed_image"])
                    result["fixed_path"] = output_path
                
                self.progress_updated.emit(1, 1)
                self.processing_finished.emit(result)
                
            elif self.mode == 'batch':
                # 批量处理图像
                result = self.processor.batch_process(
                    self.input_path, 
                    output_dir=self.output_dir,
                    report_path=self.report_path,
                    preview_callback=self.request_preview if self.preview_enabled else None
                )
                
                self.progress_updated.emit(result["summary"]["processed"], result["summary"]["total"])
                self.processing_finished.emit(result)
        
        except Exception as e:
            self.error_occurred.emit(str(e))
    
    def cancel(self):
        """取消处理"""
        self.is_running = False
        # 如果处理器有取消方法，调用它
        if hasattr(self.processor, 'cancel'):
            self.processor.cancel()
    
    def request_preview(self, preview_data):
        """
        请求预览确认
        
        Args:
            preview_data: 预览数据
            
        Returns:
            bool: 用户是否确认校正
        """
        # 生成唯一ID
        preview_id = id(preview_data)
        
        # 重置事件
        self.preview_event.clear()
        
        # 发送预览请求信号到主线程
        self.preview_requested.emit(preview_data, preview_id)
        
        # 等待主线程处理完毕
        self.preview_event.wait()
        
        # 获取结果
        result = self.preview_results.get(preview_id, False)
        
        # 清理
        if preview_id in self.preview_results:
            del self.preview_results[preview_id]
        
        return result
    
    def set_preview_result(self, preview_id, result):
        """
        设置预览结果
        
        Args:
            preview_id: 预览ID
            result: 用户确认结果
        """
        self.preview_results[preview_id] = result
        self.preview_event.set()  # 通知等待线程继续执行


class SettingsWidget(QWidget):
    """设置面板"""
    
    settings_changed = pyqtSignal(dict)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.initUI()
    
    def initUI(self):
        """初始化界面"""
        layout = QVBoxLayout(self)
        
        # 黑边检测设置
        border_group = QGroupBox("黑边检测设置")
        border_layout = QFormLayout()
        
        self.border_threshold = QSpinBox()
        self.border_threshold.setRange(0, 100)
        self.border_threshold.setValue(20)
        self.border_threshold.setToolTip("黑边检测阈值，值越小越容易检测到黑边")
        border_layout.addRow("黑边检测阈值:", self.border_threshold)
        
        self.min_border_width = QSpinBox()
        self.min_border_width.setRange(0, 100)
        self.min_border_width.setValue(10)
        self.min_border_width.setToolTip("最小黑边宽度，小于此宽度的边界将被忽略")
        border_layout.addRow("最小黑边宽度:", self.min_border_width)
        
        border_group.setLayout(border_layout)
        layout.addWidget(border_group)
        
        # 倾斜检测设置
        skew_group = QGroupBox("倾斜检测设置")
        skew_layout = QFormLayout()
        
        self.skew_angle_threshold = QDoubleSpinBox()
        self.skew_angle_threshold.setRange(0.1, 10.0)
        self.skew_angle_threshold.setValue(1.5)  # 提高默认阈值，减少误判
        self.skew_angle_threshold.setSingleStep(0.1)
        self.skew_angle_threshold.setToolTip("倾斜角度阈值，超过此角度将被视为倾斜，建议值: 1.0-2.0")
        skew_layout.addRow("倾斜角度阈值(度):", self.skew_angle_threshold)
        
        self.hough_threshold = QSpinBox()
        self.hough_threshold.setRange(10, 300)
        self.hough_threshold.setValue(100)
        self.hough_threshold.setToolTip("Hough变换阈值，值越大检测到的直线越少")
        skew_layout.addRow("Hough变换阈值:", self.hough_threshold)
        
        skew_group.setLayout(skew_layout)
        layout.addWidget(skew_group)
        
        # 其他质量设置
        quality_group = QGroupBox("质量检测设置")
        quality_layout = QFormLayout()
        
        self.min_dpi = QSpinBox()
        self.min_dpi.setRange(72, 600)
        self.min_dpi.setValue(200)
        self.min_dpi.setToolTip("最小DPI要求，低于此值将被视为低分辨率")
        quality_layout.addRow("最小DPI要求:", self.min_dpi)
        
        self.min_contrast = QSpinBox()
        self.min_contrast.setRange(10, 90)
        self.min_contrast.setValue(40)
        self.min_contrast.setToolTip("最小对比度要求，低于此值将被视为低对比度")
        quality_layout.addRow("最小对比度:", self.min_contrast)
        
        self.min_sharpness = QSpinBox()
        self.min_sharpness.setRange(10, 90)
        self.min_sharpness.setValue(50)
        self.min_sharpness.setToolTip("最小锐度要求，低于此值将被视为模糊")
        quality_layout.addRow("最小锐度:", self.min_sharpness)
        
        quality_group.setLayout(quality_layout)
        layout.addWidget(quality_group)
        
        # 添加重置和应用按钮
        button_layout = QHBoxLayout()
        
        self.reset_btn = QPushButton("重置")
        self.reset_btn.clicked.connect(self.reset_settings)
        button_layout.addWidget(self.reset_btn)
        
        self.apply_btn = QPushButton("应用")
        self.apply_btn.clicked.connect(self.apply_settings)
        button_layout.addWidget(self.apply_btn)
        
        layout.addLayout(button_layout)
        
        # 添加弹性空间
        layout.addStretch(1)
        
        # 连接信号
        self.border_threshold.valueChanged.connect(self.settings_changed_handler)
        self.min_border_width.valueChanged.connect(self.settings_changed_handler)
        self.skew_angle_threshold.valueChanged.connect(self.settings_changed_handler)
        self.hough_threshold.valueChanged.connect(self.settings_changed_handler)
        self.min_dpi.valueChanged.connect(self.settings_changed_handler)
        self.min_contrast.valueChanged.connect(self.settings_changed_handler)
        self.min_sharpness.valueChanged.connect(self.settings_changed_handler)
    
    def reset_settings(self):
        """重置设置为默认值"""
        self.border_threshold.setValue(20)
        self.min_border_width.setValue(10)
        self.skew_angle_threshold.setValue(1.5)
        self.hough_threshold.setValue(100)
        self.min_dpi.setValue(200)
        self.min_contrast.setValue(40)
        self.min_sharpness.setValue(50)
    
    def apply_settings(self):
        """应用设置"""
        config = {
            "border_threshold": self.border_threshold.value(),
            "min_border_width": self.min_border_width.value(),
            "skew_angle_threshold": self.skew_angle_threshold.value(),
            "hough_threshold": self.hough_threshold.value(),
            "min_dpi": self.min_dpi.value(),
            "min_contrast": self.min_contrast.value(),
            "min_sharpness": self.min_sharpness.value()
        }
        self.settings_changed.emit(config)
    
    def settings_changed_handler(self):
        """设置变更处理函数"""
        # 可以在这里添加一些指示设置已更改但未应用的逻辑
        pass
    
    def get_config(self):
        """获取当前配置"""
        return {
            "border_threshold": self.border_threshold.value(),
            "min_border_width": self.min_border_width.value(),
            "skew_angle_threshold": self.skew_angle_threshold.value(),
            "hough_threshold": self.hough_threshold.value(),
            "min_dpi": self.min_dpi.value(),
            "min_contrast": self.min_contrast.value(),
            "min_sharpness": self.min_sharpness.value()
        }


class SkewPreviewDialog(QDialog):
    """倾斜校正预览对话框"""
    
    def __init__(self, preview_data, parent=None):
        super().__init__(parent)
        self.preview_data = preview_data
        self.initUI()
    
    def initUI(self):
        """初始化界面"""
        self.setWindowTitle("倾斜校正预览")
        self.setMinimumSize(800, 600)
        
        layout = QVBoxLayout(self)
        
        # 显示倾斜角度
        angle_label = QLabel(f"检测到倾斜角度: {self.preview_data['angle']:.2f}度")
        angle_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(angle_label)
        
        # 图像对比区域
        images_layout = QHBoxLayout()
        
        # 原始图像
        original_group = QGroupBox("原始图像")
        original_layout = QVBoxLayout()
        self.original_image_label = QLabel()
        self.original_image_label.setAlignment(Qt.AlignCenter)
        original_layout.addWidget(self.original_image_label)
        original_group.setLayout(original_layout)
        
        # 校正后的图像
        corrected_group = QGroupBox("校正后的图像")
        corrected_layout = QVBoxLayout()
        self.corrected_image_label = QLabel()
        self.corrected_image_label.setAlignment(Qt.AlignCenter)
        corrected_layout.addWidget(self.corrected_image_label)
        corrected_group.setLayout(corrected_layout)
        
        images_layout.addWidget(original_group)
        images_layout.addWidget(corrected_group)
        layout.addLayout(images_layout)
        
        # 显示图像
        self.display_images()
        
        # 按钮区域
        buttons_layout = QHBoxLayout()
        
        self.reject_btn = QPushButton("保持原图")
        self.reject_btn.clicked.connect(self.reject)
        buttons_layout.addWidget(self.reject_btn)
        
        self.accept_btn = QPushButton("应用校正")
        self.accept_btn.clicked.connect(self.accept)
        buttons_layout.addWidget(self.accept_btn)
        
        layout.addLayout(buttons_layout)
    
    def display_images(self):
        """显示图像"""
        try:
            # 转换为QImage
            original = self.preview_data["original"]
            rotated = self.preview_data["rotated"]
            
            # 确保图像是BGR格式
            if len(original.shape) == 3:
                original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
                rotated_rgb = cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)
            else:
                original_rgb = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
                rotated_rgb = cv2.cvtColor(rotated, cv2.COLOR_GRAY2RGB)
            
            # 创建QImage
            h, w = original_rgb.shape[:2]
            original_qimage = QImage(original_rgb.data, w, h, original_rgb.strides[0], QImage.Format_RGB888)
            
            h, w = rotated_rgb.shape[:2]
            rotated_qimage = QImage(rotated_rgb.data, w, h, rotated_rgb.strides[0], QImage.Format_RGB888)
            
            # 创建QPixmap并缩放
            original_pixmap = QPixmap.fromImage(original_qimage)
            rotated_pixmap = QPixmap.fromImage(rotated_qimage)
            
            # 缩放到适合显示的大小
            max_size = 400
            original_pixmap = original_pixmap.scaled(max_size, max_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            rotated_pixmap = rotated_pixmap.scaled(max_size, max_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            
            # 设置图像
            self.original_image_label.setPixmap(original_pixmap)
            self.corrected_image_label.setPixmap(rotated_pixmap)
            
        except Exception as e:
            QMessageBox.warning(self, "错误", f"显示图像时出错: {str(e)}")


class BatchProcessingDialog(QDialog):
    """批量处理进度对话框"""
    
    def __init__(self, parent=None, total_files=0):
        super().__init__(parent)
        self.setWindowTitle("批量处理进度")
        self.setMinimumSize(400, 200)
        self.setup_ui(total_files)
        
    def setup_ui(self, total_files):
        layout = QVBoxLayout(self)
        
        # 当前处理文件信息
        self.current_file_label = QLabel("准备处理...")
        layout.addWidget(self.current_file_label)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, total_files)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)
        
        # 处理统计信息
        stats_layout = QHBoxLayout()
        
        self.processed_label = QLabel("已处理: 0")
        stats_layout.addWidget(self.processed_label)
        
        self.issues_label = QLabel("有问题: 0")
        stats_layout.addWidget(self.issues_label)
        
        self.fixed_label = QLabel("已修复: 0")
        stats_layout.addWidget(self.fixed_label)
        
        layout.addLayout(stats_layout)
        
        # 详细信息
        self.details_text = QTextEdit()
        self.details_text.setReadOnly(True)
        layout.addWidget(self.details_text)
        
        # 按钮
        button_layout = QHBoxLayout()
        
        self.cancel_button = QPushButton("取消")
        self.cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(self.cancel_button)
        
        layout.addLayout(button_layout)
        
    def update_progress(self, current, total, filename, has_issues, fixed):
        """更新进度信息"""
        self.current_file_label.setText(f"正在处理: {filename}")
        self.progress_bar.setValue(current)
        
        self.processed_label.setText(f"已处理: {current}/{total}")
        
        # 更新问题和修复计数
        issues_count = int(self.issues_label.text().split(": ")[1])
        fixed_count = int(self.fixed_label.text().split(": ")[1])
        
        if has_issues:
            issues_count += 1
            self.issues_label.setText(f"有问题: {issues_count}")
            
        if fixed:
            fixed_count += 1
            self.fixed_label.setText(f"已修复: {fixed_count}")
            
        # 添加到详细信息
        status = "有问题" if has_issues else "正常"
        fixed_status = "已修复" if fixed else "无需修复"
        self.details_text.append(f"{filename} - {status} - {fixed_status}")
        
        # 滚动到底部
        self.details_text.verticalScrollBar().setValue(
            self.details_text.verticalScrollBar().maximum()
        )


class ImageCompareDialog(QDialog):
    """图像比较对话框，用于比较原始图像和修复后的图像"""
    
    def __init__(self, original_path, fixed_path, parent=None):
        super().__init__(parent)
        self.original_path = original_path
        self.fixed_path = fixed_path
        self.zoom_factor = 1.0
        self.initUI()
        
    def initUI(self):
        """初始化界面"""
        self.setWindowTitle("图像比较")
        self.setMinimumSize(1000, 600)
        
        # 主布局
        main_layout = QVBoxLayout(self)
        
        # 图像标签
        images_layout = QHBoxLayout()
        
        # 原始图像
        original_group = QGroupBox("原始图像")
        original_layout = QVBoxLayout()
        self.original_label = QLabel()
        self.original_label.setAlignment(Qt.AlignCenter)
        self.original_label.setMinimumSize(400, 400)
        self.original_scroll = QScrollArea()
        self.original_scroll.setWidget(self.original_label)
        self.original_scroll.setWidgetResizable(True)
        original_layout.addWidget(self.original_scroll)
        original_group.setLayout(original_layout)
        
        # 修复后的图像
        fixed_group = QGroupBox("修复后的图像")
        fixed_layout = QVBoxLayout()
        self.fixed_label = QLabel()
        self.fixed_label.setAlignment(Qt.AlignCenter)
        self.fixed_label.setMinimumSize(400, 400)
        self.fixed_scroll = QScrollArea()
        self.fixed_scroll.setWidget(self.fixed_label)
        self.fixed_scroll.setWidgetResizable(True)
        fixed_layout.addWidget(self.fixed_scroll)
        fixed_group.setLayout(fixed_layout)
        
        images_layout.addWidget(original_group)
        images_layout.addWidget(fixed_group)
        main_layout.addLayout(images_layout)
        
        # 控制区域
        controls_layout = QHBoxLayout()
        
        # 缩放控制
        zoom_group = QGroupBox("缩放")
        zoom_layout = QHBoxLayout()
        
        self.zoom_out_btn = QPushButton("-")
        self.zoom_out_btn.setFixedSize(40, 40)
        self.zoom_out_btn.clicked.connect(self.zoom_out)
        zoom_layout.addWidget(self.zoom_out_btn)
        
        self.zoom_label = QLabel("100%")
        self.zoom_label.setAlignment(Qt.AlignCenter)
        zoom_layout.addWidget(self.zoom_label)
        
        self.zoom_in_btn = QPushButton("+")
        self.zoom_in_btn.setFixedSize(40, 40)
        self.zoom_in_btn.clicked.connect(self.zoom_in)
        zoom_layout.addWidget(self.zoom_in_btn)
        
        self.zoom_fit_btn = QPushButton("适应窗口")
        self.zoom_fit_btn.clicked.connect(self.zoom_fit)
        zoom_layout.addWidget(self.zoom_fit_btn)
        
        self.zoom_actual_btn = QPushButton("实际大小")
        self.zoom_actual_btn.clicked.connect(self.zoom_actual)
        zoom_layout.addWidget(self.zoom_actual_btn)
        
        zoom_group.setLayout(zoom_layout)
        controls_layout.addWidget(zoom_group)
        
        # 同步滚动复选框
        self.sync_scroll_cb = QCheckBox("同步滚动")
        self.sync_scroll_cb.setChecked(True)
        controls_layout.addWidget(self.sync_scroll_cb)
        
        # 关闭按钮
        self.close_btn = QPushButton("关闭")
        self.close_btn.clicked.connect(self.accept)
        controls_layout.addWidget(self.close_btn)
        
        main_layout.addLayout(controls_layout)
        
        # 加载图像
        self.load_images()
        
        # 连接滚动条信号
        self.original_scroll.horizontalScrollBar().valueChanged.connect(
            self.sync_horizontal_scroll_from_original
        )
        self.original_scroll.verticalScrollBar().valueChanged.connect(
            self.sync_vertical_scroll_from_original
        )
        self.fixed_scroll.horizontalScrollBar().valueChanged.connect(
            self.sync_horizontal_scroll_from_fixed
        )
        self.fixed_scroll.verticalScrollBar().valueChanged.connect(
            self.sync_vertical_scroll_from_fixed
        )
    
    def load_images(self):
        """加载图像"""
        try:
            # 加载原始图像
            self.original_pixmap = QPixmap(self.original_path)
            if self.original_pixmap.isNull():
                self.original_label.setText("无法加载原始图像")
            else:
                self.original_label.setPixmap(self.original_pixmap)
                self.original_label.resize(self.original_pixmap.size())
            
            # 加载修复后的图像
            self.fixed_pixmap = QPixmap(self.fixed_path)
            if self.fixed_pixmap.isNull():
                self.fixed_label.setText("无法加载修复后的图像")
            else:
                self.fixed_label.setPixmap(self.fixed_pixmap)
                self.fixed_label.resize(self.fixed_pixmap.size())
            
            # 设置初始缩放
            self.zoom_fit()
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载图像时出错: {str(e)}")
    
    def zoom_in(self):
        """放大图像"""
        self.zoom_factor *= 1.2
        self.update_zoom()
    
    def zoom_out(self):
        """缩小图像"""
        self.zoom_factor /= 1.2
        self.update_zoom()
    
    def zoom_fit(self):
        """缩放图像以适应窗口"""
        # 获取滚动区域的大小
        scroll_width = self.original_scroll.width() - 20  # 减去滚动条宽度
        scroll_height = self.original_scroll.height() - 20  # 减去滚动条高度
        
        # 计算缩放因子
        if not self.original_pixmap.isNull():
            width_factor = scroll_width / self.original_pixmap.width()
            height_factor = scroll_height / self.original_pixmap.height()
            self.zoom_factor = min(width_factor, height_factor)
            self.update_zoom()
    
    def zoom_actual(self):
        """显示实际大小"""
        self.zoom_factor = 1.0
        self.update_zoom()
    
    def update_zoom(self):
        """更新缩放"""
        # 更新缩放标签
        self.zoom_label.setText(f"{int(self.zoom_factor * 100)}%")
        
        # 更新原始图像
        if not self.original_pixmap.isNull():
            scaled_width = int(self.original_pixmap.width() * self.zoom_factor)
            scaled_height = int(self.original_pixmap.height() * self.zoom_factor)
            scaled_pixmap = self.original_pixmap.scaled(
                scaled_width, scaled_height, 
                Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.original_label.setPixmap(scaled_pixmap)
            self.original_label.resize(scaled_pixmap.size())
        
        # 更新修复后的图像
        if not self.fixed_pixmap.isNull():
            scaled_width = int(self.fixed_pixmap.width() * self.zoom_factor)
            scaled_height = int(self.fixed_pixmap.height() * self.zoom_factor)
            scaled_pixmap = self.fixed_pixmap.scaled(
                scaled_width, scaled_height, 
                Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.fixed_label.setPixmap(scaled_pixmap)
            self.fixed_label.resize(scaled_pixmap.size())
    
    def sync_horizontal_scroll_from_original(self, value):
        """从原始图像同步水平滚动"""
        if self.sync_scroll_cb.isChecked():
            self.fixed_scroll.horizontalScrollBar().setValue(value)
    
    def sync_vertical_scroll_from_original(self, value):
        """从原始图像同步垂直滚动"""
        if self.sync_scroll_cb.isChecked():
            self.fixed_scroll.verticalScrollBar().setValue(value)
    
    def sync_horizontal_scroll_from_fixed(self, value):
        """从修复后图像同步水平滚动"""
        if self.sync_scroll_cb.isChecked():
            self.original_scroll.horizontalScrollBar().setValue(value)
    
    def sync_vertical_scroll_from_fixed(self, value):
        """从修复后图像同步垂直滚动"""
        if self.sync_scroll_cb.isChecked():
            self.original_scroll.verticalScrollBar().setValue(value)


class ReportGeneratorDialog(QDialog):
    """报告生成对话框"""
    
    def __init__(self, results_data, summary_text, parent=None):
        """
        初始化报告生成对话框
        
        Args:
            results_data: 处理结果数据列表
            summary_text: 摘要文本
            parent: 父窗口
        """
        super().__init__(parent)
        self.results_data = results_data
        self.summary_text = summary_text
        self.initUI()
    
    def initUI(self):
        """初始化界面"""
        self.setWindowTitle("生成处理报告")
        self.setMinimumSize(600, 500)
        
        layout = QVBoxLayout(self)
        
        # 报告标题
        title_group = QGroupBox("报告标题")
        title_layout = QFormLayout()
        
        self.title_edit = QLineEdit("ArchClean 档案图像处理报告")
        title_layout.addRow("报告标题:", self.title_edit)
        
        self.subtitle_edit = QLineEdit(f"生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        title_layout.addRow("报告副标题:", self.subtitle_edit)
        
        title_group.setLayout(title_layout)
        layout.addWidget(title_group)
        
        # 报告内容选项
        content_group = QGroupBox("报告内容")
        content_layout = QVBoxLayout()
        
        self.include_summary_cb = QCheckBox("包含摘要信息")
        self.include_summary_cb.setChecked(True)
        content_layout.addWidget(self.include_summary_cb)
        
        self.include_results_cb = QCheckBox("包含处理结果表格")
        self.include_results_cb.setChecked(True)
        content_layout.addWidget(self.include_results_cb)
        
        self.include_thumbnails_cb = QCheckBox("包含图像缩略图")
        self.include_thumbnails_cb.setChecked(True)
        content_layout.addWidget(self.include_thumbnails_cb)
        
        self.include_charts_cb = QCheckBox("包含统计图表")
        self.include_charts_cb.setChecked(True)
        content_layout.addWidget(self.include_charts_cb)
        
        content_group.setLayout(content_layout)
        layout.addWidget(content_group)
        
        # 报告格式选项
        format_group = QGroupBox("报告格式")
        format_layout = QVBoxLayout()
        
        self.format_group = QButtonGroup(self)
        
        self.pdf_radio = QRadioButton("PDF文档")
        self.pdf_radio.setChecked(True)
        self.format_group.addButton(self.pdf_radio)
        format_layout.addWidget(self.pdf_radio)
        
        self.html_radio = QRadioButton("HTML网页")
        self.format_group.addButton(self.html_radio)
        format_layout.addWidget(self.html_radio)
        
        format_group.setLayout(format_layout)
        layout.addWidget(format_group)
        
        # 报告保存路径
        path_group = QGroupBox("保存路径")
        path_layout = QHBoxLayout()
        
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        path_layout.addWidget(self.path_edit)
        
        self.browse_btn = QPushButton("浏览...")
        self.browse_btn.clicked.connect(self.browse_save_path)
        path_layout.addWidget(self.browse_btn)
        
        path_group.setLayout(path_layout)
        layout.addWidget(path_group)
        
        # 按钮区域
        button_layout = QHBoxLayout()
        
        self.preview_btn = QPushButton("预览报告")
        self.preview_btn.clicked.connect(self.preview_report)
        button_layout.addWidget(self.preview_btn)
        
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(self.cancel_btn)
        
        self.generate_btn = QPushButton("生成报告")
        self.generate_btn.clicked.connect(self.generate_report)
        self.generate_btn.setEnabled(False)  # 初始禁用，直到选择保存路径
        button_layout.addWidget(self.generate_btn)
        
        layout.addLayout(button_layout)
    
    def browse_save_path(self):
        """浏览保存路径"""
        file_filter = "PDF文件 (*.pdf)" if self.pdf_radio.isChecked() else "HTML文件 (*.html)"
        file_ext = ".pdf" if self.pdf_radio.isChecked() else ".html"
        
        filename, _ = QFileDialog.getSaveFileName(
            self, "保存报告", 
            f"ArchClean_Report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}{file_ext}",
            file_filter
        )
        
        if filename:
            self.path_edit.setText(filename)
            self.generate_btn.setEnabled(True)
    
    def preview_report(self):
        """预览报告"""
        if not self.validate_inputs():
            return
            
        try:
            # 创建临时HTML内容
            html_content = self.generate_html_content()
            
            # 创建临时文档
            document = QTextDocument()
            document.setHtml(html_content)
            
            # 创建打印预览对话框
            preview_dialog = QPrintPreviewDialog(self)
            preview_dialog.paintRequested.connect(lambda printer: document.print_(printer))
            preview_dialog.exec_()
            
        except Exception as e:
            QMessageBox.critical(self, "预览错误", f"预览报告时出错: {str(e)}")
    
    def generate_report(self):
        """生成报告"""
        if not self.validate_inputs():
            return
            
        try:
            save_path = self.path_edit.text()
            
            if self.pdf_radio.isChecked():
                self.generate_pdf_report(save_path)
            else:
                self.generate_html_report(save_path)
                
            QMessageBox.information(self, "报告生成成功", f"报告已成功生成并保存到:\n{save_path}")
            self.accept()
            
        except Exception as e:
            QMessageBox.critical(self, "报告生成错误", f"生成报告时出错: {str(e)}")
    
    def validate_inputs(self):
        """验证输入"""
        if not self.path_edit.text():
            QMessageBox.warning(self, "输入错误", "请选择报告保存路径")
            return False
            
        return True
    
    def generate_html_content(self):
        """生成HTML内容"""
        # 基本HTML结构
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <title>{self.title_edit.text()}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1, h2, h3 {{ color: #333; }}
                table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .summary {{ margin: 20px 0; }}
                .thumbnail {{ max-width: 100px; max-height: 100px; }}
                .thumbnail-cell {{ width: 110px; }}
                .status-normal {{ color: green; }}
                .status-issue {{ color: red; }}
                .footer {{ margin-top: 30px; font-size: 10px; color: #666; text-align: center; }}
                .chart-container {{ display: flex; justify-content: center; margin: 20px 0; }}
            </style>
        </head>
        <body>
            <h1>{self.title_edit.text()}</h1>
            <p>{self.subtitle_edit.text()}</p>
        """
        
        # 添加摘要
        if self.include_summary_cb.isChecked():
            html += f"""
            <div class="summary">
                <h2>处理摘要</h2>
                {self.summary_text}
            </div>
            """
        
        # 添加处理结果表格
        if self.include_results_cb.isChecked():
            html += """
            <h2>处理结果详情</h2>
            <table>
                <tr>
                    <th>序号</th>
            """
            
            # 添加缩略图列
            if self.include_thumbnails_cb.isChecked():
                html += "<th>图像</th>"
                
            html += """
                    <th>文件名</th>
                    <th>状态</th>
                    <th>问题详情</th>
                    <th>处理结果</th>
                </tr>
            """
            
            # 添加表格数据
            for i, result in enumerate(self.results_data):
                html += f"<tr><td>{i+1}</td>"
                
                # 添加缩略图
                if self.include_thumbnails_cb.isChecked():
                    original_path = result["original_info"]["path"]
                    if os.path.exists(original_path):
                        # 使用base64编码图像
                        import base64
                        try:
                            img = cv2.imread(original_path)
                            if img is not None:
                                # 缩放图像
                                height, width = img.shape[:2]
                                max_size = 100
                                scale = min(max_size / width, max_size / height)
                                img = cv2.resize(img, (int(width * scale), int(height * scale)))
                                
                                # 转换为RGB
                                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                                
                                # 编码为JPEG
                                _, buffer = cv2.imencode('.jpg', img)
                                img_base64 = base64.b64encode(buffer).decode('utf-8')
                                
                                html += f'<td class="thumbnail-cell"><img src="data:image/jpeg;base64,{img_base64}" class="thumbnail" alt="缩略图"></td>'
                            else:
                                html += '<td class="thumbnail-cell">无法加载</td>'
                        except Exception:
                            html += '<td class="thumbnail-cell">加载错误</td>'
                    else:
                        html += '<td class="thumbnail-cell">文件不存在</td>'
                
                # 文件名
                filename = result["original_info"]["filename"]
                html += f"<td>{filename}</td>"
                
                # 状态
                status_class = "status-issue" if result["has_issues"] else "status-normal"
                status_text = "存在问题" if result["has_issues"] else "正常"
                html += f'<td class="{status_class}">{status_text}</td>'
                
                # 问题详情
                details = ""
                if result["has_issues"]:
                    for issue_type, issue_details in result["quality_issues"].items():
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
                html += f"<td>{details}</td>"
                
                # 处理结果
                result_text = ""
                if result["has_issues"]:
                    if "processing_details" in result:
                        processing_details = result["processing_details"]
                        if "black_borders" in processing_details:
                            borders = processing_details["black_borders"]["borders_removed"]
                            result_text += f"已裁剪黑边: 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px<br>"
                        
                        if "skew_correction" in processing_details:
                            angle = processing_details["skew_correction"]["angle"]
                            user_confirmed = processing_details["skew_correction"].get("user_confirmed")
                            if user_confirmed == True:
                                result_text += f"已校正倾斜: {angle:.2f}度 (用户确认)<br>"
                            elif user_confirmed == False:
                                result_text += f"未校正倾斜: {angle:.2f}度 (用户拒绝)<br>"
                            else:
                                result_text += f"已校正倾斜: {angle:.2f}度 (自动)<br>"
                        
                        if "contrast" in processing_details:
                            result_text += f"已增强对比度: 使用{processing_details['contrast']['method']}<br>"
                        
                        if "sharpness" in processing_details:
                            result_text += f"已增强锐度: 使用{processing_details['sharpness']['method']}<br>"
                    
                    if not result_text:
                        result_text = "已修复" if "fixed_path" in result else "无需修复"
                else:
                    result_text = "无需修复"
                html += f"<td>{result_text}</td></tr>"
                
            html += "</table>"
        
        # 添加统计图表
        if self.include_charts_cb.isChecked():
            html += """
            <h2>统计图表</h2>
            <p>此功能需要在浏览器中查看HTML报告才能正常显示图表。</p>
            
            <div class="chart-container">
                <div id="issue-chart" style="width: 400px; height: 300px;"></div>
                <div id="fix-chart" style="width: 400px; height: 300px;"></div>
            </div>
            
            <script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
            <script>
                // 在HTML报告中加载后执行
                window.onload = function() {
                    // 统计数据
                    var totalFiles = {len(self.results_data)};
                    var issueFiles = {sum(1 for r in self.results_data if r["has_issues"])};
                    var fixedFiles = {sum(1 for r in self.results_data if r["has_issues"] and "fixed_path" in r)};
                    
                    // 问题类型统计
                    var issueTypes = {{}};
                    """
            
            # 添加JavaScript代码来统计问题类型
            html += """
                    for (var i = 0; i < totalFiles; i++) {
                        var result = window.reportData[i];
                        if (result.has_issues) {
                            for (var issueType in result.quality_issues) {
                                if (!issueTypes[issueType]) {
                                    issueTypes[issueType] = 0;
                                }
                                issueTypes[issueType]++;
                            }
                        }
                    }
                    
                    // 创建问题分布图表
                    var issueChart = echarts.init(document.getElementById('issue-chart'));
                    var issueOption = {
                        title: {
                            text: '问题分布',
                            left: 'center'
                        },
                        tooltip: {
                            trigger: 'item',
                            formatter: '{b}: {c} ({d}%)'
                        },
                        legend: {
                            orient: 'vertical',
                            left: 'left',
                        },
                        series: [
                            {
                                name: '问题分布',
                                type: 'pie',
                                radius: '50%',
                                data: [
                                    {value: totalFiles - issueFiles, name: '正常'},
                                    {value: issueFiles, name: '存在问题'}
                                ],
                                emphasis: {
                                    itemStyle: {
                                        shadowBlur: 10,
                                        shadowOffsetX: 0,
                                        shadowColor: 'rgba(0, 0, 0, 0.5)'
                                    }
                                }
                            }
                        ]
                    };
                    issueChart.setOption(issueOption);
                    
                    // 创建修复状态图表
                    var fixChart = echarts.init(document.getElementById('fix-chart'));
                    var fixOption = {
                        title: {
                            text: '修复状态',
                            left: 'center'
                        },
                        tooltip: {
                            trigger: 'item',
                            formatter: '{b}: {c} ({d}%)'
                        },
                        legend: {
                            orient: 'vertical',
                            left: 'left',
                        },
                        series: [
                            {
                                name: '修复状态',
                                type: 'pie',
                                radius: '50%',
                                data: [
                                    {value: totalFiles - issueFiles, name: '无需修复'},
                                    {value: fixedFiles, name: '已修复'},
                                    {value: issueFiles - fixedFiles, name: '未修复'}
                                ],
                                emphasis: {
                                    itemStyle: {
                                        shadowBlur: 10,
                                        shadowOffsetX: 0,
                                        shadowColor: 'rgba(0, 0, 0, 0.5)'
                                    }
                                }
                            }
                        ]
                    };
                    fixChart.setOption(fixOption);
                };
                
                // 报告数据
                window.reportData = JSON.parse('""" + json.dumps([{
                    "has_issues": r["has_issues"],
                    "quality_issues": r["quality_issues"] if r["has_issues"] else {},
                    "fixed": "fixed_path" in r
                } for r in self.results_data]) + """');
            </script>
            """
        
        # 添加页脚
        html += """
            <div class="footer">
                <p>由 ArchClean 生成 - 档案图像清洁工具</p>
            </div>
        </body>
        </html>
        """
        
        return html
    
    def generate_pdf_report(self, save_path):
        """生成PDF报告"""
        # 创建打印机对象
        printer = QPrinter(QPrinter.HighResolution)
        printer.setOutputFormat(QPrinter.PdfFormat)
        printer.setOutputFileName(save_path)
        printer.setPageMargins(15, 15, 15, 15, QPrinter.Millimeter)
        
        # 创建HTML文档
        document = QTextDocument()
        document.setHtml(self.generate_html_content())
        
        # 设置文档页面大小
        document.setPageSize(printer.pageRect().size())
        
        # 打印到PDF
        document.print_(printer)
    
    def generate_html_report(self, save_path):
        """生成HTML报告"""
        html_content = self.generate_html_content()
        
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(html_content)


class LogViewerDialog(QDialog):
    """日志查看对话框"""
    
    def __init__(self, logger, parent=None):
        """
        初始化日志查看对话框
        
        Args:
            logger: 日志记录器
            parent: 父窗口
        """
        super().__init__(parent)
        self.logger = logger
        self.initUI()
    
    def initUI(self):
        """初始化界面"""
        self.setWindowTitle("操作日志")
        self.setMinimumSize(800, 600)
        
        layout = QVBoxLayout(self)
        
        # 日志显示区域
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setLineWrapMode(QTextEdit.NoWrap)  # 不自动换行
        font = QFont("Courier New", 10)  # 使用等宽字体
        self.log_text.setFont(font)
        layout.addWidget(self.log_text)
        
        # 控制区域
        controls_layout = QHBoxLayout()
        
        # 刷新按钮
        self.refresh_btn = QPushButton("刷新")
        self.refresh_btn.clicked.connect(self.refresh_logs)
        controls_layout.addWidget(self.refresh_btn)
        
        # 日志条数选择
        self.log_count_label = QLabel("显示条数:")
        controls_layout.addWidget(self.log_count_label)
        
        self.log_count_combo = QComboBox()
        self.log_count_combo.addItems(["100", "500", "1000", "全部"])
        self.log_count_combo.currentTextChanged.connect(self.refresh_logs)
        controls_layout.addWidget(self.log_count_combo)
        
        # 导出按钮
        self.export_btn = QPushButton("导出日志")
        self.export_btn.clicked.connect(self.export_logs)
        controls_layout.addWidget(self.export_btn)
        
        # 关闭按钮
        self.close_btn = QPushButton("关闭")
        self.close_btn.clicked.connect(self.accept)
        controls_layout.addWidget(self.close_btn)
        
        layout.addLayout(controls_layout)
        
        # 加载日志
        self.refresh_logs()
    
    def refresh_logs(self):
        """刷新日志显示"""
        count_text = self.log_count_combo.currentText()
        if count_text == "全部":
            count = None
        else:
            count = int(count_text)
        
        logs = self.logger.get_logs(count)
        self.log_text.setPlainText("".join(logs))
        
        # 滚动到底部
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )
    
    def export_logs(self):
        """导出日志"""
        filename, _ = QFileDialog.getSaveFileName(
            self, "导出日志", 
            f"ArchClean_Logs_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            "文本文件 (*.txt)"
        )
        
        if not filename:
            return
        
        try:
            with open(self.logger.log_file, 'r', encoding='utf-8') as src:
                with open(filename, 'w', encoding='utf-8') as dst:
                    dst.write(src.read())
            
            QMessageBox.information(self, "导出成功", f"日志已成功导出到:\n{filename}")
        except Exception as e:
            QMessageBox.critical(self, "导出错误", f"导出日志时出错:\n{str(e)}")


class MainWindow(QMainWindow):
    """主窗口"""
    
    def __init__(self):
        super().__init__()
        
        # 初始化日志记录器
        self.logger = Logger()
        self.logger.info("应用程序启动")
        
        # 初始化处理器
        self.processor = ImageProcessor()
        
        # 初始化界面
        self.initUI()
        
        # 设置信号连接
        self.setup_connections()
        
        # 处理线程
        self.processing_thread = None
        
        # 记录启动日志
        self.logger.info(f"应用程序初始化完成，操作系统: {platform.system()} {platform.version()}")
    
    def initUI(self):
        """初始化界面"""
        # 设置窗口
        self.setWindowTitle("档案图像自动化质检工具V1.0")
        # 增大初始窗口尺寸
        self.setGeometry(100, 100, 1400, 900)
        
        # 创建菜单栏
        menubar = self.menuBar()
        
        # 文件菜单
        file_menu = menubar.addMenu('文件')
        
        self.open_file_action = QAction('打开图像文件', self)
        self.open_file_action.setShortcut('Ctrl+O')
        file_menu.addAction(self.open_file_action)
        
        self.open_dir_action = QAction('打开图像文件夹', self)
        self.open_dir_action.setShortcut('Ctrl+D')
        file_menu.addAction(self.open_dir_action)
        
        file_menu.addSeparator()
        
        self.export_csv_action = QAction('导出结果为CSV', self)
        file_menu.addAction(self.export_csv_action)
        
        self.export_pdf_action = QAction('导出结果为PDF', self)
        file_menu.addAction(self.export_pdf_action)
        
        self.generate_report_action = QAction('生成处理报告', self)
        self.generate_report_action.setShortcut('Ctrl+R')
        file_menu.addAction(self.generate_report_action)
        
        file_menu.addSeparator()
        
        self.exit_action = QAction('退出', self)
        self.exit_action.setShortcut('Ctrl+Q')
        file_menu.addAction(self.exit_action)
        
        # 设置菜单
        settings_menu = menubar.addMenu('设置')
        
        self.save_config_action = QAction('保存当前配置', self)
        settings_menu.addAction(self.save_config_action)
        
        self.load_config_action = QAction('加载配置文件', self)
        settings_menu.addAction(self.load_config_action)
        
        self.reset_config_action = QAction('恢复默认设置', self)
        settings_menu.addAction(self.reset_config_action)
        
        # 工具菜单
        tools_menu = menubar.addMenu('工具')
        
        self.ocr_action = QAction('OCR文字识别', self)
        tools_menu.addAction(self.ocr_action)
        
        self.log_action = QAction('查看操作日志', self)
        tools_menu.addAction(self.log_action)
        
        # 帮助菜单
        help_menu = menubar.addMenu('帮助')
        
        self.help_action = QAction('使用帮助', self)
        help_menu.addAction(self.help_action)
        
        self.about_action = QAction('关于', self)
        help_menu.addAction(self.about_action)
        
        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QHBoxLayout(central_widget)
        
        # 左侧面板（设置和操作）
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # 添加设置面板
        self.settings_widget = SettingsWidget()
        self.settings_widget.settings_changed.connect(self.update_settings)
        left_layout.addWidget(self.settings_widget)
        
        # 添加操作按钮
        operation_group = QGroupBox("操作")
        operation_layout = QVBoxLayout()
        
        # 单文件处理
        self.single_file_btn = QPushButton("处理单个图像")
        self.single_file_btn.clicked.connect(self.process_single_file)
        operation_layout.addWidget(self.single_file_btn)
        
        # 批量处理
        self.batch_process_btn = QPushButton("批量处理图像")
        self.batch_process_btn.clicked.connect(self.process_batch)
        operation_layout.addWidget(self.batch_process_btn)
        
        # 添加打开文件夹按钮
        self.open_dir_btn = QPushButton("打开图像文件夹")
        self.open_dir_btn.clicked.connect(self.open_directory)
        operation_layout.addWidget(self.open_dir_btn)
        
        # 添加报告生成按钮
        self.report_btn = QPushButton("生成处理报告")
        self.report_btn.clicked.connect(self.generate_report)
        operation_layout.addWidget(self.report_btn)
        
        # 添加设置按钮
        self.settings_btn = QPushButton("参数设置")
        self.settings_btn.clicked.connect(self.show_settings_dialog)
        operation_layout.addWidget(self.settings_btn)
        
        # 添加预览校正选项
        self.preview_correction_cb = QCheckBox("预览并确认倾斜校正")
        self.preview_correction_cb.setChecked(True)
        self.preview_correction_cb.setToolTip("启用此选项将在校正倾斜前显示预览并请求确认")
        operation_layout.addWidget(self.preview_correction_cb)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%v/%m (%p%)")
        operation_layout.addWidget(self.progress_bar)
        
        operation_group.setLayout(operation_layout)
        left_layout.addWidget(operation_group)
        
        # 添加到主布局
        main_layout.addWidget(left_panel, 1)
        
        # 右侧面板（结果显示）
        right_panel = QTabWidget()
        
        # 结果表格页
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(4)  # 增加一列用于显示处理结果
        self.results_table.setHorizontalHeaderLabels(["文件名", "状态", "问题详情", "处理结果"])
        # 修改列宽设置，允许用户调整列宽
        self.results_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Interactive)
        self.results_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Interactive)
        self.results_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Interactive)
        self.results_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Interactive)
        # 设置默认列宽
        self.results_table.setColumnWidth(0, 200)
        self.results_table.setColumnWidth(1, 100)
        self.results_table.setColumnWidth(2, 300)
        self.results_table.setColumnWidth(3, 200)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.results_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        # 设置表格行高自动调整
        self.results_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.results_table.itemDoubleClicked.connect(self.show_image_details)
        right_panel.addTab(self.results_table, "处理结果")
        
        # 摘要页
        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        right_panel.addTab(self.summary_text, "摘要")
        
        # 添加到主布局
        main_layout.addWidget(right_panel, 3)
        
        # 状态栏
        self.statusBar().showMessage("就绪")
    
    def update_settings(self, config):
        """更新处理器设置"""
        self.processor = ImageProcessor(config)
        self.statusBar().showMessage("设置已更新")
    
    def process_single_file(self):
        """处理单个图像文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图像文件", "test_images", 
            "图像文件 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff);;所有文件 (*)"
        )
        
        if not file_path:
            return
        
        # 检查文件是否存在
        if not os.path.exists(file_path):
            QMessageBox.critical(self, "错误", f"文件不存在: {file_path}")
            return
        
        # 询问是否保存修复后的图像
        save_fixed = QMessageBox.question(
            self, "保存修复结果", 
            "是否保存修复后的图像？",
            QMessageBox.Yes | QMessageBox.No, 
            QMessageBox.Yes
        )
        
        output_dir = None
        if save_fixed == QMessageBox.Yes:
            output_dir = QFileDialog.getExistingDirectory(self, "选择输出目录")
            if not output_dir:
                return
        
        # 禁用按钮，避免重复操作
        self.single_file_btn.setEnabled(False)
        self.batch_process_btn.setEnabled(False)
        
        # 清空之前的结果
        self.results_table.setRowCount(0)
        self.summary_text.clear()
        
        # 创建并启动处理线程
        self.processing_thread = ProcessingThread(
            processor=self.processor,
            mode='single',
            input_path=file_path,
            output_dir=output_dir,
            preview_enabled=self.preview_correction_cb.isChecked()
        )
        
        self.processing_thread.progress_updated.connect(self.update_progress)
        self.processing_thread.processing_finished.connect(self.handle_single_result)
        self.processing_thread.error_occurred.connect(self.handle_error)
        self.processing_thread.finished.connect(self.processing_finished)
        # 连接预览请求信号
        self.processing_thread.preview_requested.connect(self.handle_preview_request)
        
        self.statusBar().showMessage("正在处理图像...")
        self.processing_thread.start()
    
    def process_batch(self):
        """批量处理图像"""
        try:
            # 选择输入目录
            input_dir = QFileDialog.getExistingDirectory(self, "选择输入目录")
            if not input_dir:
                return
            
            # 记录日志
            self.logger.info(f"批量处理 - 选择输入目录: {input_dir}")
            
            # 选择输出目录
            output_dir = QFileDialog.getExistingDirectory(self, "选择输出文件夹")
            if not output_dir:
                return
            
            # 记录日志
            self.logger.info(f"批量处理 - 选择输出目录: {output_dir}")
            
            # 获取图像文件列表
            image_files = []
            for root, _, files in os.walk(input_dir):
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')):
                        image_files.append(os.path.join(root, file))
            
            if not image_files:
                self.logger.warning(f"批量处理 - 目录中没有找到图像文件: {input_dir}")
                QMessageBox.warning(self, "无图像文件", "所选文件夹中没有找到图像文件")
                return
            
            # 记录日志
            self.logger.info(f"批量处理 - 找到 {len(image_files)} 个图像文件")
            
            # 创建进度对话框
            progress = QProgressDialog("处理图像中...", "取消", 0, len(image_files), self)
            progress.setWindowTitle("批量处理")
            progress.setWindowModality(Qt.WindowModal)
            progress.show()
            
            # 处理结果
            results = []
            issues_count = 0
            fixed_count = 0
            
            # 清空之前的结果
            self.results_table.setRowCount(0)
            self.summary_text.clear()
            
            # 记录日志
            self.logger.info("批量处理 - 开始处理图像")
            
            # 处理每个图像
            for i, image_path in enumerate(image_files):
                if progress.wasCanceled():
                    self.logger.info("批量处理 - 用户取消处理")
                    break
                
                # 更新进度
                progress.setValue(i)
                progress.setLabelText(f"正在处理: {os.path.basename(image_path)}")
                QApplication.processEvents()
                
                try:
                    # 处理单个图像
                    result = self.processor.process_image(
                        image_path,
                        preview_callback=None  # 批处理时不使用预览
                    )
                    
                    # 确保结果字典包含所有必要的键
                    if not "success" in result:
                        result["success"] = False
                    
                    if not "has_issues" in result:
                        result["has_issues"] = False
                    
                    if not "quality_issues" in result:
                        result["quality_issues"] = {}
                    
                    if not "original_info" in result:
                        result["original_info"] = {
                            "filename": os.path.basename(image_path),
                            "path": image_path,
                            "size": (0, 0)
                        }
                    
                    # 保存修复后的图像
                    if result["success"] and result["has_issues"] and "fixed_image" in result and result["fixed_image"] is not None:
                        try:
                            # 创建输出路径
                            rel_path = os.path.relpath(image_path, input_dir)
                            output_path = os.path.join(output_dir, rel_path)
                            output_dir_path = os.path.dirname(output_path)
                            
                            # 确保输出目录存在
                            os.makedirs(output_dir_path, exist_ok=True)
                            
                            # 修改输出文件名，添加"_fixed"后缀
                            name, ext = os.path.splitext(output_path)
                            output_path = f"{name}_fixed{ext}"
                            
                            # 保存图像
                            cv2.imwrite(output_path, result["fixed_image"])
                            result["fixed_path"] = output_path
                            fixed_count += 1
                            
                            # 记录日志
                            self.logger.info(f"批量处理 - 保存修复图像: {output_path}")
                        except Exception as save_error:
                            error_msg = f"保存修复后的图像时出错: {str(save_error)}"
                            self.logger.error(f"批量处理 - {error_msg}")
                            print(error_msg)
                            with open("image_error.txt", "a", encoding="utf-8") as f:
                                f.write(f"保存修复后的图像 {image_path} 时出错: {str(save_error)}\n")
                                f.write(traceback.format_exc() + "\n\n")
                    
                    # 统计问题
                    if result["has_issues"]:
                        issues_count += 1
                        # 记录日志
                        issue_types = ", ".join(result["quality_issues"].keys())
                        self.logger.info(f"批量处理 - 图像存在问题: {os.path.basename(image_path)}, 问题类型: {issue_types}")
                    
                    # 添加到结果列表
                    results.append(result)
                    
                    # 添加到结果表格
                    row = self.results_table.rowCount()
                    self.results_table.insertRow(row)
                    
                    # 文件名
                    filename = result["original_info"]["filename"]
                    filename_item = QTableWidgetItem(filename)
                    filename_item.setData(Qt.UserRole, result)
                    self.results_table.setItem(row, 0, filename_item)
                    
                    # 状态
                    status = "存在问题" if result["has_issues"] else "正常"
                    status_item = QTableWidgetItem(status)
                    status_item.setForeground(Qt.red if result["has_issues"] else Qt.green)
                    self.results_table.setItem(row, 1, status_item)
                    
                    # 问题详情
                    details = ""
                    if result["has_issues"]:
                        for issue_type, issue_details in result["quality_issues"].items():
                            if issue_type == "black_borders":
                                borders = issue_details["borders"]
                                details += f"黑边: 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px\n"
                            elif issue_type == "skew":
                                details += f"倾斜: {issue_details['angle']:.2f}度\n"
                            elif issue_type == "low_resolution":
                                details += f"低分辨率: {issue_details['dpi']:.1f} DPI\n"
                            elif issue_type == "low_contrast":
                                details += f"低对比度: {issue_details['value']:.1f}\n"
                            elif issue_type == "low_sharpness":
                                details += f"低锐度: {issue_details['value']:.1f}\n"
                    else:
                        details = "无问题"
                    
                    details_item = QTableWidgetItem(details)
                    details_item.setToolTip(details)
                    self.results_table.setItem(row, 2, details_item)
                    
                    # 处理结果
                    result_text = ""
                    if result["has_issues"]:
                        if "processing_details" in result:
                            processing_details = result["processing_details"]
                            if "black_borders" in processing_details:
                                borders = processing_details["black_borders"]["borders_removed"]
                                result_text += f"已裁剪黑边: 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px\n"
                            
                            if "skew_correction" in processing_details:
                                angle = processing_details["skew_correction"]["angle"]
                                user_confirmed = processing_details["skew_correction"].get("user_confirmed")
                                if user_confirmed == True:
                                    result_text += f"已校正倾斜: {angle:.2f}度 (用户确认)\n"
                                elif user_confirmed == False:
                                    result_text += f"未校正倾斜: {angle:.2f}度 (用户拒绝)\n"
                                else:
                                    result_text += f"已校正倾斜: {angle:.2f}度 (自动)\n"
                            
                            if "contrast" in processing_details:
                                result_text += f"已增强对比度: 使用{processing_details['contrast']['method']}\n"
                            
                            if "sharpness" in processing_details:
                                result_text += f"已增强锐度: 使用{processing_details['sharpness']['method']}\n"
                        
                        if not result_text:
                            result_text = "已修复" if "fixed_path" in result else "无需修复"
                    else:
                        result_text = "无需修复"
                    
                    result_item = QTableWidgetItem(result_text)
                    if "fixed_path" in result:
                        result_item.setToolTip(f"修复后的图像已保存到: {result['fixed_path']}")
                    self.results_table.setItem(row, 3, result_item)
                    
                except Exception as e:
                    error_msg = f"处理图像 {image_path} 时出错: {str(e)}"
                    self.logger.error(f"批量处理 - {error_msg}")
                    print(error_msg)
                    # 将错误写入日志
                    with open("image_error.txt", "a", encoding="utf-8") as f:
                        f.write(f"处理图像 {image_path} 时出错: {str(e)}\n")
                        f.write(traceback.format_exc() + "\n\n")
                    
                    # 添加错误记录到结果表格
                    row = self.results_table.rowCount()
                    self.results_table.insertRow(row)
                    
                    # 文件名
                    filename = os.path.basename(image_path)
                    filename_item = QTableWidgetItem(filename)
                    self.results_table.setItem(row, 0, filename_item)
                    
                    # 状态
                    status_item = QTableWidgetItem("处理失败")
                    status_item.setForeground(Qt.red)
                    self.results_table.setItem(row, 1, status_item)
                    
                    # 错误详情
                    details_item = QTableWidgetItem(f"错误: {str(e)}")
                    details_item.setToolTip(str(e))
                    self.results_table.setItem(row, 2, details_item)
                    
                    # 处理结果
                    result_item = QTableWidgetItem("处理失败")
                    self.results_table.setItem(row, 3, result_item)
            
            # 关闭进度对话框
            progress.setValue(len(image_files))
            
            # 更新摘要
            total = len(results)
            if total > 0:
                # 统计问题类型
                issue_types = {
                    "black_borders": 0,
                    "skew": 0,
                    "low_resolution": 0,
                    "low_contrast": 0,
                    "low_sharpness": 0
                }
                
                for result in results:
                    if result.get("has_issues", False):
                        for issue_type in result.get("quality_issues", {}):
                            if issue_type in issue_types:
                                issue_types[issue_type] += 1
                
                # 构建HTML摘要
                summary_html = f"""
                <h2>批处理结果摘要</h2>
                <p><b>总计处理图像:</b> {len(image_files)}</p>
                <p><b>成功处理:</b> {total}</p>
                <p><b>处理失败:</b> {len(image_files) - total}</p>
                <p><b>存在问题:</b> {issues_count} ({100*issues_count/total:.1f}% 如果成功处理的图像)</p>
                <p><b>已修复:</b> {fixed_count} ({100*fixed_count/total:.1f}% 如果成功处理的图像)</p>
                """
                
                # 添加问题类型统计
                if sum(issue_types.values()) > 0:
                    summary_html += "<p><b>问题类型统计:</b></p><ul>"
                    for issue_type, count in issue_types.items():
                        if count > 0:
                            if issue_type == "black_borders":
                                summary_html += f"<li>黑边: {count} ({100*count/total:.1f}%)</li>"
                            elif issue_type == "skew":
                                summary_html += f"<li>倾斜: {count} ({100*count/total:.1f}%)</li>"
                            elif issue_type == "low_resolution":
                                summary_html += f"<li>低分辨率: {count} ({100*count/total:.1f}%)</li>"
                            elif issue_type == "low_contrast":
                                summary_html += f"<li>低对比度: {count} ({100*count/total:.1f}%)</li>"
                            elif issue_type == "low_sharpness":
                                summary_html += f"<li>低锐度: {count} ({100*count/total:.1f}%)</li>"
                    summary_html += "</ul>"
                
                # 更新摘要文本
                self.summary_text.setHtml(summary_html)
                
                # 记录日志
                self.logger.info(f"批量处理完成 - 总计: {len(image_files)}, 成功: {total}, 失败: {len(image_files) - total}, 有问题: {issues_count}, 已修复: {fixed_count}")
            else:
                # 如果没有成功处理的图像，显示简单摘要
                summary_html = f"""
                <h2>批处理结果摘要</h2>
                <p><b>总计处理图像:</b> {len(image_files)}</p>
                <p><b>成功处理:</b> 0</p>
                <p><b>处理失败:</b> {len(image_files)}</p>
                <p>所有图像处理失败，请检查日志文件了解详细错误信息。</p>
                """
                self.summary_text.setHtml(summary_html)
                
                # 记录日志
                self.logger.error(f"批量处理完成 - 所有图像处理失败，总计: {len(image_files)}")
            
            # 显示完成消息
            QMessageBox.information(self, "批处理完成", f"已处理 {len(image_files)} 个图像\n成功: {total}\n失败: {len(image_files) - total}\n有问题: {issues_count}\n已修复: {fixed_count}")
            
        except Exception as e:
            error_msg = f"批处理错误: {str(e)}\n{traceback.format_exc()}"
            self.logger.critical(f"批量处理 - 严重错误: {str(e)}")
            QMessageBox.critical(self, "批处理错误", f"批处理过程中发生错误:\n{str(e)}")
            print(error_msg)
            
            # 将错误写入日志
            with open("batch_error.txt", "w", encoding="utf-8") as f:
                f.write(error_msg)
    
    def update_progress(self, current, total):
        """更新进度条"""
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
    
    def handle_single_result(self, result):
        """处理单个图像的结果"""
        if not result["success"]:
            self.statusBar().showMessage(f"处理失败: {result.get('error', '未知错误')}")
            return
        
        # 添加到结果表格
        row = self.results_table.rowCount()
        self.results_table.insertRow(row)
        
        # 文件名
        filename = result["original_info"]["filename"]
        filename_item = QTableWidgetItem(filename)
        # 将完整的处理结果存储在第一列的item的data中
        filename_item.setData(Qt.UserRole, result)
        self.results_table.setItem(row, 0, filename_item)
        
        # 状态
        status = "存在问题" if result["has_issues"] else "正常"
        status_item = QTableWidgetItem(status)
        status_item.setForeground(Qt.red if result["has_issues"] else Qt.green)
        self.results_table.setItem(row, 1, status_item)
        
        # 问题详情
        details = ""
        if result["has_issues"]:
            for issue_type, issue_details in result["quality_issues"].items():
                if issue_type == "black_borders":
                    borders = issue_details["borders"]
                    details += f"黑边: 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px\n"
                elif issue_type == "skew":
                    details += f"倾斜: {issue_details['angle']:.2f}度\n"
                elif issue_type == "low_resolution":
                    details += f"低分辨率: {issue_details['dpi']:.1f} DPI\n"
                elif issue_type == "low_contrast":
                    details += f"低对比度: {issue_details['value']:.1f}\n"
                elif issue_type == "low_sharpness":
                    details += f"低锐度: {issue_details['value']:.1f}\n"
        else:
            details = "无问题"
        
        details_item = QTableWidgetItem(details)
        details_item.setToolTip(details)  # 添加工具提示，鼠标悬停时显示完整内容
        self.results_table.setItem(row, 2, details_item)
        
        # 处理结果
        result_text = ""
        if result["has_issues"]:
            if "processing_details" in result:
                processing_details = result["processing_details"]
                if "black_borders" in processing_details:
                    borders = processing_details["black_borders"]["borders_removed"]
                    result_text += f"已裁剪黑边: 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px\n"
                
                if "skew_correction" in processing_details:
                    angle = processing_details["skew_correction"]["angle"]
                    user_confirmed = processing_details["skew_correction"].get("user_confirmed")
                    if user_confirmed == True:
                        result_text += f"已校正倾斜: {angle:.2f}度 (用户确认)\n"
                    elif user_confirmed == False:
                        result_text += f"未校正倾斜: {angle:.2f}度 (用户拒绝)\n"
                    else:
                        result_text += f"已校正倾斜: {angle:.2f}度 (自动)\n"
                
                if "contrast" in processing_details:
                    result_text += f"已增强对比度: 使用{processing_details['contrast']['method']}\n"
                
                if "sharpness" in processing_details:
                    result_text += f"已增强锐度: 使用{processing_details['sharpness']['method']}\n"
            
            if not result_text:
                result_text = "已修复" if "fixed_path" in result else "无需修复"
        else:
            result_text = "无需修复"
        
        result_item = QTableWidgetItem(result_text)
        if "fixed_path" in result:
            result_item.setToolTip(f"修复后的图像已保存到: {result['fixed_path']}")
        self.results_table.setItem(row, 3, result_item)
        
        # 更新摘要
        self.summary_text.setText(f"""
        <h2>处理结果摘要</h2>
        <p><b>文件名:</b> {filename}</p>
        <p><b>尺寸:</b> {result['original_info']['size'][0]}x{result['original_info']['size'][1]}</p>
        <p><b>状态:</b> {status}</p>
        <p><b>问题详情:</b></p>
        <pre>{details}</pre>
        """)
        
        if "processing_details" in result:
            self.summary_text.append("<p><b>处理详情:</b></p>")
            self.summary_text.append(f"<pre>{result_text}</pre>")
        
        if "fixed_path" in result:
            self.summary_text.append(f"<p><b>修复后的图像已保存到:</b> {result['fixed_path']}</p>")
        
        self.statusBar().showMessage("处理完成")
    
    def handle_batch_result(self, result):
        """处理批量处理的结果"""
        if not result["success"]:
            self.statusBar().showMessage(f"批处理失败: {result.get('error', '未知错误')}")
            return
        
        # 添加结果到表格
        for item_result in result["results"]:
            if not item_result["success"]:
                continue
                
            row = self.results_table.rowCount()
            self.results_table.insertRow(row)
            
            # 文件名
            filename = item_result["original_info"]["filename"]
            filename_item = QTableWidgetItem(filename)
            # 将完整的处理结果存储在第一列的item的data中
            filename_item.setData(Qt.UserRole, item_result)
            self.results_table.setItem(row, 0, filename_item)
            
            # 状态
            status = "存在问题" if item_result["has_issues"] else "正常"
            status_item = QTableWidgetItem(status)
            status_item.setForeground(Qt.red if item_result["has_issues"] else Qt.green)
            self.results_table.setItem(row, 1, status_item)
            
            # 问题详情
            details = ""
            if item_result["has_issues"]:
                for issue_type, issue_details in item_result["quality_issues"].items():
                    if issue_type == "black_borders":
                        borders = issue_details["borders"]
                        details += f"黑边: 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px\n"
                    elif issue_type == "skew":
                        details += f"倾斜: {issue_details['angle']:.2f}度\n"
                    elif issue_type == "low_resolution":
                        details += f"低分辨率: {issue_details['dpi']:.1f} DPI\n"
                    elif issue_type == "low_contrast":
                        details += f"低对比度: {issue_details['value']:.1f}\n"
                    elif issue_type == "low_sharpness":
                        details += f"低锐度: {issue_details['value']:.1f}\n"
            else:
                details = "无问题"
            
            details_item = QTableWidgetItem(details)
            details_item.setToolTip(details)  # 添加工具提示，鼠标悬停时显示完整内容
            self.results_table.setItem(row, 2, details_item)
            
            # 处理结果
            result_text = ""
            if item_result["has_issues"]:
                if "processing_details" in item_result:
                    processing_details = item_result["processing_details"]
                    if "black_borders" in processing_details:
                        borders = processing_details["black_borders"]["borders_removed"]
                        result_text += f"已裁剪黑边: 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px\n"
                    
                    if "skew_correction" in processing_details:
                        angle = processing_details["skew_correction"]["angle"]
                        user_confirmed = processing_details["skew_correction"].get("user_confirmed")
                        if user_confirmed == True:
                            result_text += f"已校正倾斜: {angle:.2f}度 (用户确认)\n"
                        elif user_confirmed == False:
                            result_text += f"未校正倾斜: {angle:.2f}度 (用户拒绝)\n"
                        else:
                            result_text += f"已校正倾斜: {angle:.2f}度 (自动)\n"
                    
                    if "contrast" in processing_details:
                        result_text += f"已增强对比度: 使用{processing_details['contrast']['method']}\n"
                    
                    if "sharpness" in processing_details:
                        result_text += f"已增强锐度: 使用{processing_details['sharpness']['method']}\n"
                
                if not result_text:
                    result_text = "已修复" if "fixed_path" in item_result else "无需修复"
            else:
                result_text = "无需修复"
            
            result_item = QTableWidgetItem(result_text)
            if "fixed_path" in item_result:
                result_item.setToolTip(f"修复后的图像已保存到: {item_result['fixed_path']}")
            self.results_table.setItem(row, 3, result_item)
        
        # 更新摘要
        summary = result["summary"]
        
        summary_text = f"""
        <h2>批处理结果摘要</h2>
        <p><b>总计处理图像:</b> {summary['total']}</p>
        <p><b>成功处理:</b> {summary['processed']}</p>
        <p><b>存在问题:</b> {summary['with_issues']} ({100*summary['with_issues']/summary['total']:.1f}%)</p>
        """
        
        if summary["issues_by_type"]:
            summary_text += "<p><b>问题类型统计:</b></p><ul>"
            for issue_type, count in summary["issues_by_type"].items():
                if issue_type == "black_borders":
                    summary_text += f"<li>黑边: {count} ({100*count/summary['total']:.1f}%)</li>"
                elif issue_type == "skew":
                    summary_text += f"<li>倾斜: {count} ({100*count/summary['total']:.1f}%)</li>"
                elif issue_type == "low_resolution":
                    summary_text += f"<li>低分辨率: {count} ({100*count/summary['total']:.1f}%)</li>"
                elif issue_type == "low_contrast":
                    summary_text += f"<li>低对比度: {count} ({100*count/summary['total']:.1f}%)</li>"
                elif issue_type == "low_sharpness":
                    summary_text += f"<li>低锐度: {count} ({100*count/summary['total']:.1f}%)</li>"
            summary_text += "</ul>"
        
        if "output_dir" in result:
            summary_text += f"<p><b>修复后的图像已保存到:</b> {result['output_dir']}</p>"
        
        if "report_path" in result:
            summary_text += f"<p><b>报告已生成:</b> {result['report_path']}</p>"
        
        self.summary_text.setText(summary_text)
        
        self.statusBar().showMessage("批处理完成")
    
    def handle_error(self, error_msg):
        """处理错误"""
        QMessageBox.critical(self, "错误", error_msg)
        self.statusBar().showMessage(f"处理出错: {error_msg}")
        
        # 记录错误日志
        import logging
        logging.error(f"处理图像时出错: {error_msg}")
        
        # 重新启用按钮
        self.single_file_btn.setEnabled(True)
        self.batch_process_btn.setEnabled(True)
    
    def processing_finished(self):
        """处理完成后的清理工作"""
        # 重新启用按钮
        self.single_file_btn.setEnabled(True)
        self.batch_process_btn.setEnabled(True)
    
    def show_image_details(self, item):
        """显示图像详细信息"""
        # 获取选中的行
        row = item.row()
        filename = self.results_table.item(row, 0).text()
        
        # 获取完整的处理结果
        result = self.results_table.item(row, 0).data(Qt.UserRole)
        if not result:
            QMessageBox.information(self, "提示", "无法获取图像处理结果")
            return
        
        # 创建详情对话框
        details_dialog = QDialog(self)
        details_dialog.setWindowTitle(f"图像详情 - {filename}")
        details_dialog.setMinimumSize(800, 600)
        
        # 布局
        layout = QVBoxLayout(details_dialog)
        
        # 添加图像信息
        info_group = QGroupBox("基本信息")
        info_layout = QFormLayout()
        
        # 文件路径
        path_label = QLabel(result["original_info"]["path"])
        path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        info_layout.addRow("文件路径:", path_label)
        
        # 图像尺寸
        if "size" in result["original_info"]:
            size = result["original_info"]["size"]
            info_layout.addRow("图像尺寸:", QLabel(f"{size[0]}x{size[1]}"))
        
        # 处理状态
        status = "存在问题" if result["has_issues"] else "正常"
        status_label = QLabel(status)
        status_label.setStyleSheet("color: red;" if result["has_issues"] else "color: green;")
        info_layout.addRow("处理状态:", status_label)
        
        info_group.setLayout(info_layout)
        layout.addWidget(info_group)
        
        # 如果有问题，显示问题详情
        if result["has_issues"]:
            issues_group = QGroupBox("问题详情")
            issues_layout = QVBoxLayout()
            
            issues_text = QTextEdit()
            issues_text.setReadOnly(True)
            
            details = ""
            for issue_type, issue_details in result["quality_issues"].items():
                if issue_type == "black_borders":
                    borders = issue_details["borders"]
                    details += f"<p><b>黑边:</b> 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px</p>"
                elif issue_type == "skew":
                    details += f"<p><b>倾斜:</b> {issue_details['angle']:.2f}度</p>"
                elif issue_type == "low_resolution":
                    details += f"<p><b>低分辨率:</b> {issue_details['dpi']:.1f} DPI</p>"
                elif issue_type == "low_contrast":
                    details += f"<p><b>低对比度:</b> {issue_details['value']:.1f}</p>"
                elif issue_type == "low_sharpness":
                    details += f"<p><b>低锐度:</b> {issue_details['value']:.1f}</p>"
            
            issues_text.setHtml(details)
            issues_layout.addWidget(issues_text)
            
            issues_group.setLayout(issues_layout)
            layout.addWidget(issues_group)
        
        # 添加图像显示区域
        images_group = QGroupBox("图像对比")
        images_layout = QHBoxLayout()
        
        # 原始图像
        original_group = QGroupBox("原始图像")
        original_layout = QVBoxLayout()
        original_image_label = QLabel()
        original_image_label.setAlignment(Qt.AlignCenter)
        original_layout.addWidget(original_image_label)
        original_group.setLayout(original_layout)
        
        # 修复后的图像
        fixed_group = QGroupBox("修复后的图像")
        fixed_layout = QVBoxLayout()
        fixed_image_label = QLabel()
        fixed_image_label.setAlignment(Qt.AlignCenter)
        fixed_layout.addWidget(fixed_image_label)
        fixed_group.setLayout(fixed_layout)
        
        # 加载图像
        try:
            # 加载原始图像
            original_path = result["original_info"]["path"]
            if os.path.exists(original_path):
                pixmap = QPixmap(original_path)
                if not pixmap.isNull():
                    pixmap = pixmap.scaled(400, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                    original_image_label.setPixmap(pixmap)
                else:
                    original_image_label.setText("无法加载图像")
            else:
                original_image_label.setText("文件不存在")
            
            # 加载修复后的图像
            if "fixed_path" in result:
                fixed_path = result["fixed_path"]
                if os.path.exists(fixed_path):
                    pixmap = QPixmap(fixed_path)
                    if not pixmap.isNull():
                        pixmap = pixmap.scaled(400, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                        fixed_image_label.setPixmap(pixmap)
                    else:
                        fixed_image_label.setText("无法加载图像")
                else:
                    fixed_image_label.setText("文件不存在")
            else:
                fixed_image_label.setText("无修复图像")
        except Exception as e:
            QMessageBox.warning(self, "错误", f"加载图像时出错: {str(e)}")
        
        images_layout.addWidget(original_group)
        images_layout.addWidget(fixed_group)
        images_group.setLayout(images_layout)
        layout.addWidget(images_group)
        
        # 添加关闭按钮
        close_button = QPushButton("关闭")
        close_button.clicked.connect(details_dialog.accept)
        layout.addWidget(close_button)
        
        # 显示对话框
        details_dialog.setLayout(layout)
        details_dialog.exec_()

    # 添加槽函数
    @pyqtSlot(dict, int)
    def handle_preview_request(self, preview_data, preview_id):
        """
        处理预览请求
        
        Args:
            preview_data: 预览数据
            preview_id: 预览ID
        """
        # 在主线程中显示预览对话框
        dialog = SkewPreviewDialog(preview_data, self)
        # 模态显示对话框，阻塞直到用户做出选择
        result = dialog.exec_() == QDialog.Accepted
        
        # 将结果发送回处理线程
        self.processing_thread.set_preview_result(preview_id, result)

    def export_to_csv(self):
        """导出结果到CSV文件"""
        if self.results_table.rowCount() == 0:
            QMessageBox.warning(self, "导出错误", "没有可导出的结果")
            return
            
        # 获取保存路径
        filename, _ = QFileDialog.getSaveFileName(
            self, "保存CSV文件", "", "CSV文件 (*.csv)"
        )
        
        if not filename:
            return
            
        try:
            with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                # 写入表头
                headers = ["文件名", "状态", "问题详情", "处理结果", "原始路径", "修复后路径"]
                writer.writerow(headers)
                
                # 写入数据
                for row in range(self.results_table.rowCount()):
                    row_data = []
                    # 获取表格中的数据
                    for col in range(4):  # 前4列是表格显示的内容
                        item = self.results_table.item(row, col)
                        row_data.append(item.text() if item else "")
                    
                    # 获取存储在第一列的完整结果数据
                    result_data = self.results_table.item(row, 0).data(Qt.UserRole)
                    original_path = os.path.abspath(result_data["original_info"]["path"])
                    fixed_path = result_data.get("fixed_path", "")
                    
                    row_data.append(original_path)
                    row_data.append(fixed_path)
                    
                    writer.writerow(row_data)
                    
            self.statusBar().showMessage(f"结果已导出到 {filename}")
        except Exception as e:
            QMessageBox.critical(self, "导出错误", f"导出CSV时出错: {str(e)}")
    
    def export_to_pdf(self):
        """导出结果到PDF文件"""
        if self.results_table.rowCount() == 0:
            QMessageBox.warning(self, "导出错误", "没有可导出的结果")
            return
            
        # 获取保存路径
        filename, _ = QFileDialog.getSaveFileName(
            self, "保存PDF文件", "", "PDF文件 (*.pdf)"
        )
        
        if not filename:
            return
            
        try:
            # 创建打印机对象
            printer = QPrinter(QPrinter.HighResolution)
            printer.setOutputFormat(QPrinter.PdfFormat)
            printer.setOutputFileName(filename)
            
            # 创建HTML文档
            document = QTextDocument()
            html = """
            <html>
            <head>
                <style>
                    body { font-family: Arial, sans-serif; }
                    table { width: 100%; border-collapse: collapse; }
                    th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
                    th { background-color: #f2f2f2; }
                    h1, h2 { color: #333; }
                    .summary { margin-top: 20px; }
                    .footer { margin-top: 30px; font-size: 10px; color: #666; }
                </style>
            </head>
            <body>
                <h1>ArchClean 处理报告</h1>
                <p>生成时间: {}</p>
                
                <h2>处理结果</h2>
                <table>
                    <tr>
                        <th>文件名</th>
                        <th>状态</th>
                        <th>问题详情</th>
                        <th>处理结果</th>
                    </tr>
            """.format(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            
            # 添加表格数据
            for row in range(self.results_table.rowCount()):
                html += "<tr>"
                for col in range(4):
                    item = self.results_table.item(row, col)
                    text = item.text() if item else ""
                    # 替换换行符为HTML换行
                    text = text.replace("\n", "<br>")
                    html += f"<td>{text}</td>"
                html += "</tr>"
                
            html += "</table>"
            
            # 添加摘要
            html += """
                <div class="summary">
                    <h2>摘要</h2>
                    {}
                </div>
            """.format(self.summary_text.toHtml())
            
            # 添加页脚
            html += """
                <div class="footer">
                    <p>由 ArchClean 生成 - 档案图像清洁工具</p>
                </div>
            </body>
            </html>
            """
            
            document.setHtml(html)
            document.print_(printer)
            
            self.statusBar().showMessage(f"报告已导出到 {filename}")
        except Exception as e:
            QMessageBox.critical(self, "导出错误", f"导出PDF时出错: {str(e)}")

    def show_settings_dialog(self):
        """显示设置对话框"""
        dialog = QDialog(self)
        dialog.setWindowTitle("设置")
        dialog.setMinimumSize(500, 400)
        
        layout = QVBoxLayout(dialog)
        
        # 添加设置部件
        settings_widget = SettingsWidget(dialog)
        settings_widget.settings_changed.connect(self.update_settings)
        layout.addWidget(settings_widget)
        
        # 添加按钮区域
        button_layout = QHBoxLayout()
        
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dialog.reject)
        button_layout.addWidget(cancel_btn)
        
        ok_btn = QPushButton("确定")
        ok_btn.clicked.connect(lambda: self.apply_settings_and_close(settings_widget, dialog))
        button_layout.addWidget(ok_btn)
        
        layout.addLayout(button_layout)
        
        # 显示对话框
        dialog.exec_()
    
    def apply_settings_and_close(self, settings_widget, dialog):
        """应用设置并关闭对话框"""
        config = settings_widget.get_config()
        self.update_settings(config)
        dialog.accept()
    
    def update_settings(self, config):
        """更新处理器设置"""
        self.processor = ImageProcessor(config)
        self.statusBar().showMessage("设置已更新")
    
    def show_about_dialog(self):
        """显示关于对话框"""
        about_text = """
        <h2>档案图像自动化质检工具V1.0</h2>
        <p>版本: 1.0</p>
        <p>档案图像自动化质检工具是一款专为档案图像设计的自动化质量检测和修复工具。</p>
        <p>主要功能:</p>
        <ul>
            <li>黑边检测与裁剪</li>
            <li>倾斜检测与校正</li>
            <li>分辨率检测</li>
            <li>对比度检测与增强</li>
            <li>锐度检测与增强</li>
        </ul>
        <p>© 源踔科技（成都）有限公司 版权所有</p>
        """
        
        QMessageBox.about(self, "关于 档案图像自动化质检工具", about_text)
    
    def show_help_dialog(self):
        """显示帮助对话框"""
        help_text = """
        <h2>档案图像自动化质检工具V1.0 使用指南</h2>
        
        <h3>软件简介</h3>
        <p>档案图像自动化质检工具是一款专为档案图像设计的自动化质量检测和修复工具，由源踔科技（成都）有限公司开发。该工具可以自动检测和修复档案图像中的常见问题，如黑边、倾斜、低分辨率、低对比度和低锐度等，并提供OCR文字识别功能。</p>
        
        <h3>主菜单功能</h3>
        <ul>
            <li><b>文件菜单</b>：
                <ul>
                    <li>打开图像文件 - 选择单个图像文件进行处理</li>
                    <li>打开图像文件夹 - 选择包含多个图像的文件夹进行批量处理</li>
                    <li>导出结果为CSV - 将处理结果导出为CSV格式</li>
                    <li>导出结果为PDF - 将处理结果导出为PDF格式</li>
                    <li>生成处理报告 - 创建包含处理结果和统计信息的详细报告</li>
                    <li>退出 - 关闭应用程序</li>
                </ul>
            </li>
            <li><b>设置菜单</b>：
                <ul>
                    <li>保存当前配置 - 将当前参数设置保存为JSON文件</li>
                    <li>加载配置文件 - 从JSON文件加载参数设置</li>
                    <li>恢复默认设置 - 将所有参数重置为默认值</li>
                </ul>
            </li>
            <li><b>工具菜单</b>：
                <ul>
                    <li>OCR文字识别 - 打开OCR文字识别对话框，识别图像中的文字</li>
                    <li>查看操作日志 - 查看软件操作和处理过程的日志记录</li>
                </ul>
            </li>
            <li><b>帮助菜单</b>：
                <ul>
                    <li>使用帮助 - 显示本使用指南</li>
                    <li>关于 - 显示软件版本和版权信息</li>
                </ul>
            </li>
        </ul>
        
        <h3>基本操作流程</h3>
        <ol>
            <li><b>处理单个图像</b>：
                <ul>
                    <li>点击"处理单个图像"按钮或从"文件"菜单选择"打开图像文件"</li>
                    <li>选择要处理的图像文件</li>
                    <li>选择是否保存修复后的图像，如果选择"是"，则需要指定输出目录</li>
                    <li>等待处理完成，结果将显示在右侧表格中</li>
                </ul>
            </li>
            <li><b>批量处理图像</b>：
                <ul>
                    <li>点击"批量处理图像"按钮或从"文件"菜单选择"打开图像文件夹"</li>
                    <li>选择包含图像的文件夹</li>
                    <li>选择输出目录，用于保存修复后的图像</li>
                    <li>等待处理完成，进度将在对话框中显示</li>
                    <li>处理结果将显示在右侧表格中，摘要信息显示在"摘要"标签页</li>
                </ul>
            </li>
            <li><b>参数设置</b>：
                <ul>
                    <li>使用左侧的设置面板调整处理参数</li>
                    <li>可以设置黑边检测阈值、最小黑边宽度、倾斜角度阈值等参数</li>
                    <li>点击"应用"按钮使设置生效</li>
                    <li>点击"重置"按钮恢复默认设置</li>
                </ul>
            </li>
        </ol>
        
        <h3>OCR文字识别功能</h3>
        <p>本软件集成了OCR文字识别功能，可以识别图像中的文字内容：</p>
        <ol>
            <li>从"工具"菜单选择"OCR文字识别"或点击工具栏中的OCR按钮</li>
            <li>在打开的对话框中，选择图像文件或文件夹</li>
            <li>设置识别选项：
                <ul>
                    <li>识别语言 - 支持中文简体、中文繁体、英文、日文、韩文和自动检测</li>
                    <li>图像预处理 - 提供多种预处理选项，包括二值化、自适应二值化、高斯模糊、锐化、对比度增强等</li>
                    <li>识别模式 - 精确模式、快速模式和手写体模式</li>
                    <li>页面分割模式 - 控制如何分割页面内容</li>
                </ul>
            </li>
            <li>点击"开始识别"按钮开始OCR处理</li>
            <li>识别结果将显示在文本区域，可以直接编辑修正识别错误</li>
            <li>可以使用"复制结果"按钮复制文本到剪贴板，或使用"保存结果"按钮保存到文件</li>
        </ol>
        <p>特别说明：手写体优化和数字手写体优化是针对手写文档的特殊预处理模式，可以提高手写文字的识别率。</p>
        
        <h3>结果查看与导出</h3>
        <ul>
            <li><b>处理结果表格</b>：
                <ul>
                    <li>显示每个处理文件的文件名、状态、问题详情和处理结果</li>
                    <li>双击表格行可查看图像详情，包括原始图像和修复后的图像对比</li>
                    <li>右键点击表格行可显示上下文菜单，提供更多操作选项</li>
                </ul>
            </li>
            <li><b>右键菜单选项</b>：
                <ul>
                    <li>查看原图 - 使用系统默认程序打开原始图像</li>
                    <li>查看修复后图像 - 使用系统默认程序打开修复后的图像</li>
                    <li>对比原图和修复后图像 - 打开图像比较对话框，可以并排比较原图和修复后的图像</li>
                    <li>打开原图所在文件夹 - 在文件资源管理器中打开原始图像所在的文件夹</li>
                    <li>打开修复后图像所在文件夹 - 在文件资源管理器中打开修复后图像所在的文件夹</li>
                    <li>导出此结果为CSV - 将当前选中的处理结果导出为CSV文件</li>
                </ul>
            </li>
            <li><b>导出选项</b>：
                <ul>
                    <li>CSV导出 - 将所有处理结果导出为CSV格式，包含文件名、状态、问题详情等信息</li>
                    <li>PDF导出 - 将处理结果生成为PDF报告</li>
                    <li>处理报告 - 生成包含详细统计和图表的HTML或PDF格式报告</li>
                </ul>
            </li>
        </ul>
        
        <h3>配置管理</h3>
        <p>软件支持保存和加载配置，方便在不同的处理场景中快速切换参数设置：</p>
        <ul>
            <li>保存当前配置 - 将当前的处理参数保存为JSON文件</li>
            <li>加载配置文件 - 从JSON文件加载之前保存的参数设置</li>
            <li>恢复默认设置 - 将所有参数重置为默认值</li>
        </ul>
        
        <h3>操作日志</h3>
        <ul>
            <li>系统会自动记录所有操作和处理过程</li>
            <li>可以在"工具"菜单中选择"查看操作日志"来查看日志</li>
            <li>日志可以导出为文本文件以便进一步分析</li>
            <li>日志记录包括操作时间、操作类型和详细信息</li>
        </ul>
        
        <h3>技术支持</h3>
        <p>如果您在使用过程中遇到任何问题，或有任何建议和反馈，请联系源踔科技（成都）有限公司获取技术支持。</p>
        """
        
        help_dialog = QDialog(self)
        help_dialog.setWindowTitle("帮助")
        help_dialog.setMinimumSize(800, 600)
        
        layout = QVBoxLayout(help_dialog)
        
        text_edit = QTextEdit()
        text_edit.setReadOnly(True)
        text_edit.setHtml(help_text)
        layout.addWidget(text_edit)
        
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(help_dialog.accept)
        layout.addWidget(close_btn)
        
        help_dialog.exec_()
        
    def show_log_dialog(self):
        """显示日志对话框"""
        log_dialog = LogViewerDialog(self.logger, self)
        log_dialog.exec_()
        
    def show_ocr_dialog(self):
        """显示OCR文字识别对话框"""
        try:
            # 记录日志
            self.logger.info("打开OCR文字识别对话框")
            
            # 导入OCRDialog类
            from archclean.gui.ocr_dialog import OCRDialog
            
            # 创建并显示对话框
            ocr_dialog = OCRDialog(self)
            ocr_dialog.exec_()
        except ImportError as e:
            QMessageBox.critical(self, "OCR错误", f"无法加载OCR模块: {str(e)}\n请确保已安装pytesseract库和Tesseract-OCR")
            self.logger.error(f"OCR模块加载失败: {str(e)}")
        except Exception as e:
            QMessageBox.critical(self, "OCR错误", f"打开OCR对话框时出错: {str(e)}")
            self.logger.error(f"打开OCR对话框出错: {str(e)}")

    def open_directory(self):
        """打开文件夹进行批处理"""
        directory = QFileDialog.getExistingDirectory(self, "选择图像文件夹")
        if not directory:
            return
            
        # 选择输出目录
        output_dir = QFileDialog.getExistingDirectory(self, "选择输出文件夹")
        if not output_dir:
            return
            
        # 获取处理设置
        settings = self.get_settings()
        
        # 获取目录中的图像文件数量
        image_count = 0
        for root, _, files in os.walk(directory):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')):
                    image_count += 1
        
        if image_count == 0:
            QMessageBox.warning(self, "无图像文件", "所选文件夹中没有找到图像文件")
            return
            
        # 创建并显示进度对话框
        self.progress_dialog = BatchProcessingDialog(self, image_count)
        
        # 创建处理线程
        self.worker_thread = ProcessingThread(self.processor, 'batch', directory, output_dir, None, self.preview_correction_cb.isChecked())
        self.worker_thread.processing_finished.connect(self.handle_batch_result)
        self.worker_thread.batch_progress_signal.connect(self.update_batch_progress)
        self.worker_thread.error_occurred.connect(self.handle_error)
        
        # 连接取消按钮
        self.progress_dialog.cancel_button.clicked.connect(self.cancel_processing)
        
        # 启动线程
        self.worker_thread.start()
        
        # 显示对话框
        result = self.progress_dialog.exec_()
        
        # 如果用户取消，则终止线程
        if result == QDialog.Rejected and self.worker_thread.isRunning():
            self.worker_thread.cancel()
            self.worker_thread.wait()
            self.statusBar().showMessage("批处理已取消")
    
    def update_batch_progress(self, current, total, filename, has_issues, fixed):
        """更新批处理进度"""
        if hasattr(self, 'progress_dialog'):
            self.progress_dialog.update_progress(current, total, filename, has_issues, fixed)
    
    def cancel_processing(self):
        """取消处理"""
        if self.worker_thread and self.worker_thread.isRunning():
            self.worker_thread.cancel()
            
    def get_settings(self):
        """获取处理设置"""
        # 这里应该从设置对话框获取设置
        # 暂时返回默认设置
        return {
            "detect_black_borders": True,
            "detect_skew": True,
            "detect_resolution": True,
            "detect_contrast": True,
            "detect_sharpness": True,
            "auto_fix": True,
            "black_border_threshold": 20,
            "skew_angle_threshold": 1.0,
            "resolution_threshold": 150,
            "contrast_threshold": 30,
            "sharpness_threshold": 50
        }

    def setup_connections(self):
        """设置信号连接"""
        # 按钮连接
        # 注释掉有问题的行
        # self.open_file_btn.clicked.connect(self.open_file)
        self.open_dir_btn.clicked.connect(self.open_directory)
        self.settings_btn.clicked.connect(self.show_settings_dialog)
        self.report_btn.clicked.connect(self.generate_report)
        
        # 菜单动作连接
        self.open_file_action.triggered.connect(self.open_file)
        self.open_dir_action.triggered.connect(self.open_directory)
        self.export_csv_action.triggered.connect(self.export_to_csv)
        self.export_pdf_action.triggered.connect(self.export_to_pdf)
        self.generate_report_action.triggered.connect(self.generate_report)
        self.exit_action.triggered.connect(self.close)
        
        # 设置菜单连接
        self.save_config_action.triggered.connect(self.save_config)
        self.load_config_action.triggered.connect(self.load_config)
        self.reset_config_action.triggered.connect(self.reset_config)
        
        # 工具菜单连接
        self.ocr_action.triggered.connect(self.show_ocr_dialog)
        self.log_action.triggered.connect(self.show_log_dialog)
        self.about_action.triggered.connect(self.show_about_dialog)
        self.help_action.triggered.connect(self.show_help_dialog)
        
        # 表格选择连接
        self.results_table.itemSelectionChanged.connect(self.update_details_view)
        
        # 表格右键菜单
        self.results_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.results_table.customContextMenuRequested.connect(self.show_context_menu)
        
    def save_config(self):
        """保存当前配置到文件"""
        try:
            # 获取当前配置
            config = self.settings_widget.get_config()
            
            # 选择保存路径
            filename, _ = QFileDialog.getSaveFileName(
                self, "保存配置文件", "", "JSON文件 (*.json)"
            )
            
            if not filename:
                return
            
            # 保存配置到JSON文件
            import json
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=4, ensure_ascii=False)
            
            self.statusBar().showMessage(f"配置已保存到: {filename}")
            self.logger.info(f"配置已保存到: {filename}")
            
            QMessageBox.information(self, "保存成功", f"配置已成功保存到:\n{filename}")
        
        except Exception as e:
            QMessageBox.critical(self, "保存配置失败", f"保存配置时出错: {str(e)}")
            self.logger.error(f"保存配置失败: {str(e)}")
    
    def load_config(self):
        """从文件加载配置"""
        try:
            # 选择配置文件
            filename, _ = QFileDialog.getOpenFileName(
                self, "加载配置文件", "", "JSON文件 (*.json)"
            )
            
            if not filename:
                return
            
            # 从JSON文件加载配置
            import json
            with open(filename, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            # 应用配置到设置部件
            self.settings_widget.border_threshold.setValue(config.get("border_threshold", 20))
            self.settings_widget.min_border_width.setValue(config.get("min_border_width", 10))
            self.settings_widget.skew_angle_threshold.setValue(config.get("skew_angle_threshold", 1.5))
            self.settings_widget.hough_threshold.setValue(config.get("hough_threshold", 100))
            self.settings_widget.min_dpi.setValue(config.get("min_dpi", 200))
            self.settings_widget.min_contrast.setValue(config.get("min_contrast", 40))
            self.settings_widget.min_sharpness.setValue(config.get("min_sharpness", 50))
            
            # 更新处理器
            self.update_settings(config)
            
            self.statusBar().showMessage(f"配置已从 {filename} 加载")
            self.logger.info(f"配置已从 {filename} 加载")
            
            QMessageBox.information(self, "加载成功", f"配置已成功从以下文件加载:\n{filename}")
        
        except Exception as e:
            QMessageBox.critical(self, "加载配置失败", f"加载配置时出错: {str(e)}")
            self.logger.error(f"加载配置失败: {str(e)}")
    
    def reset_config(self):
        """恢复默认设置"""
        try:
            # 确认对话框
            reply = QMessageBox.question(
                self, "恢复默认设置", 
                "确定要恢复所有设置为默认值吗？\n这将覆盖当前的设置。",
                QMessageBox.Yes | QMessageBox.No, 
                QMessageBox.No
            )
            
            if reply != QMessageBox.Yes:
                return
            
            # 重置设置部件
            self.settings_widget.reset_settings()
            
            # 应用设置
            config = self.settings_widget.get_config()
            self.update_settings(config)
            
            self.statusBar().showMessage("已恢复默认设置")
            self.logger.info("已恢复默认设置")
            
            QMessageBox.information(self, "重置成功", "所有设置已恢复为默认值")
        
        except Exception as e:
            QMessageBox.critical(self, "重置设置失败", f"重置设置时出错: {str(e)}")
            self.logger.error(f"重置设置失败: {str(e)}")

    def show_context_menu(self, position):
        """显示结果表格的右键菜单"""
        # 获取当前选中的行
        indexes = self.results_table.selectedIndexes()
        if not indexes:
            return
            
        # 获取选中行的第一列数据，其中包含完整的处理结果
        row = indexes[0].row()
        item = self.results_table.item(row, 0)
        if not item:
            return
            
        result_data = item.data(Qt.UserRole)
        if not result_data:
            return
            
        # 创建右键菜单
        context_menu = QMenu(self)
        
        # 查看原图
        view_original_action = QAction("查看原图", self)
        view_original_action.triggered.connect(lambda: self.view_image(result_data["original_info"]["path"]))
        context_menu.addAction(view_original_action)
        
        # 查看修复后图像（如果有）
        if "fixed_path" in result_data and result_data["fixed_path"]:
            view_fixed_action = QAction("查看修复后图像", self)
            view_fixed_action.triggered.connect(lambda: self.view_image(result_data["fixed_path"]))
            context_menu.addAction(view_fixed_action)
        
        # 添加图像比较功能
        compare_action = QAction("对比原图和修复后图像", self)
        compare_action.triggered.connect(lambda: self.compare_images(
            result_data["original_info"]["path"], result_data["fixed_path"]
        ))
        context_menu.addAction(compare_action)
        
        context_menu.addSeparator()
        
        # 打开原图所在文件夹
        open_original_folder_action = QAction("打开原图所在文件夹", self)
        open_original_folder_action.triggered.connect(lambda: self.open_file_location(result_data["original_info"]["path"]))
        context_menu.addAction(open_original_folder_action)
        
        # 打开修复后图像所在文件夹（如果有）
        if "fixed_path" in result_data and result_data["fixed_path"]:
            open_fixed_folder_action = QAction("打开修复后图像所在文件夹", self)
            open_fixed_folder_action.triggered.connect(lambda: self.open_file_location(result_data["fixed_path"]))
            context_menu.addAction(open_fixed_folder_action)
        
        context_menu.addSeparator()
        
        # 导出单个结果
        export_single_csv_action = QAction("导出此结果为CSV", self)
        export_single_csv_action.triggered.connect(lambda: self.export_single_to_csv(result_data))
        context_menu.addAction(export_single_csv_action)
        
        # 显示菜单
        context_menu.exec_(self.results_table.mapToGlobal(position))
        
    def view_image(self, image_path):
        """查看图像"""
        try:
            # 使用系统默认程序打开图像
            if platform.system() == 'Windows':
                os.startfile(image_path)
            elif platform.system() == 'Darwin':  # macOS
                subprocess.call(('open', image_path))
            else:  # Linux
                subprocess.call(('xdg-open', image_path))
                
        except Exception as e:
            QMessageBox.critical(self, "查看图像失败", f"无法打开图像: {str(e)}")
            
    def open_file_location(self, file_path):
        """打开文件所在文件夹"""
        try:
            if platform.system() == 'Windows':
                # 在Windows上打开资源管理器并选中文件
                subprocess.call(f'explorer /select,"{file_path}"', shell=True)
            elif platform.system() == 'Darwin':  # macOS
                subprocess.call(['open', os.path.dirname(os.path.abspath(file_path))])
            else:  # Linux
                subprocess.call(['xdg-open', os.path.dirname(os.path.abspath(file_path))])
                
        except Exception as e:
            QMessageBox.critical(self, "打开文件位置失败", f"无法打开文件位置: {str(e)}")
            
    def export_single_to_csv(self, result_data):
        """导出单个结果到CSV文件"""
        # 获取保存路径
        filename, _ = QFileDialog.getSaveFileName(
            self, "保存CSV文件", "", "CSV文件 (*.csv)"
        )
        
        if not filename:
            return
            
        try:
            with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                # 写入表头
                headers = ["文件名", "状态", "问题详情", "处理结果", "原始路径", "修复后路径"]
                writer.writerow(headers)
                
                # 准备数据
                filename = result_data["original_info"]["filename"]
                status = "存在问题" if result_data["has_issues"] else "正常"
                
                # 问题详情
                details = ""
                if result_data["has_issues"]:
                    for issue_type, issue_details in result_data["quality_issues"].items():
                        if issue_type == "black_borders":
                            borders = issue_details["borders"]
                            details += f"黑边: 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px\n"
                        elif issue_type == "skew":
                            details += f"倾斜: {issue_details['angle']:.2f}度\n"
                        elif issue_type == "low_resolution":
                            details += f"低分辨率: {issue_details['dpi']:.1f} DPI\n"
                        elif issue_type == "low_contrast":
                            details += f"低对比度: {issue_details['value']:.1f}\n"
                        elif issue_type == "low_sharpness":
                            details += f"低锐度: {issue_details['value']:.1f}\n"
                else:
                    details = "无问题"
                
                # 处理结果
                result_text = ""
                if result_data["has_issues"]:
                    if "processing_details" in result_data:
                        processing_details = result_data["processing_details"]
                        if "black_borders" in processing_details:
                            borders = processing_details["black_borders"]["borders_removed"]
                            result_text += f"已裁剪黑边: 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px\n"
                        
                        if "skew_correction" in processing_details:
                            angle = processing_details["skew_correction"]["angle"]
                            user_confirmed = processing_details["skew_correction"].get("user_confirmed")
                            if user_confirmed == True:
                                result_text += f"已校正倾斜: {angle:.2f}度 (用户确认)\n"
                            elif user_confirmed == False:
                                result_text += f"未校正倾斜: {angle:.2f}度 (用户拒绝)\n"
                            else:
                                result_text += f"已校正倾斜: {angle:.2f}度 (自动)\n"
                        
                        if "contrast" in processing_details:
                            result_text += f"已增强对比度: 使用{processing_details['contrast']['method']}\n"
                        
                        if "sharpness" in processing_details:
                            result_text += f"已增强锐度: 使用{processing_details['sharpness']['method']}\n"
                    
                    if not result_text:
                        result_text = "已修复" if "fixed_path" in result_data else "无需修复"
                else:
                    result_text = "无需修复"
                
                # 路径信息
                original_path = os.path.abspath(result_data["original_info"]["path"])
                fixed_path = result_data.get("fixed_path", "")
                
                # 写入数据
                writer.writerow([filename, status, details, result_text, original_path, fixed_path])
                
            self.statusBar().showMessage(f"结果已导出到 {filename}")
        except Exception as e:
            QMessageBox.critical(self, "导出错误", f"导出CSV时出错: {str(e)}")

    def compare_images(self, original_path, fixed_path):
        """比较原始图像和修复后的图像"""
        dialog = ImageCompareDialog(original_path, fixed_path, self)
        dialog.exec_()

    def generate_report(self):
        """生成处理报告"""
        if self.results_table.rowCount() == 0:
            QMessageBox.warning(self, "生成报告", "没有可用的处理结果")
            return
        
        # 收集所有处理结果数据
        results_data = []
        for row in range(self.results_table.rowCount()):
            item = self.results_table.item(row, 0)
            if item and item.data(Qt.UserRole):
                results_data.append(item.data(Qt.UserRole))
        
        # 获取摘要文本
        summary_text = self.summary_text.toHtml()
        
        # 创建报告生成对话框
        report_dialog = ReportGeneratorDialog(results_data, summary_text, self)
        report_dialog.exec_()

    def open_file(self):
        """打开并处理单个图像文件"""
        # 复用process_single_file方法的逻辑
        self.process_single_file()

    def update_details_view(self):
        """更新详情视图，根据选中的表格行显示相应的摘要信息"""
        selected_items = self.results_table.selectedItems()
        if not selected_items:
            return
            
        # 获取选中行的第一列数据，其中包含完整的处理结果
        row = selected_items[0].row()
        item = self.results_table.item(row, 0)
        if not item:
            return
            
        result_data = item.data(Qt.UserRole)
        if not result_data:
            return
            
        # 更新摘要文本
        filename = result_data["original_info"]["filename"]
        status = "存在问题" if result_data["has_issues"] else "正常"
        
        # 构建HTML摘要
        summary_html = f"""
        <h2>处理结果摘要</h2>
        <p><b>文件名:</b> {filename}</p>
        <p><b>尺寸:</b> {result_data['original_info']['size'][0]}x{result_data['original_info']['size'][1]}</p>
        <p><b>状态:</b> {status}</p>
        """
        
        # 添加问题详情
        if result_data["has_issues"]:
            summary_html += "<p><b>问题详情:</b></p><ul>"
            for issue_type, issue_details in result_data["quality_issues"].items():
                if issue_type == "black_borders":
                    borders = issue_details["borders"]
                    summary_html += f"<li>黑边: 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px</li>"
                elif issue_type == "skew":
                    summary_html += f"<li>倾斜: {issue_details['angle']:.2f}度</li>"
                elif issue_type == "low_resolution":
                    summary_html += f"<li>低分辨率: {issue_details['dpi']:.1f} DPI</li>"
                elif issue_type == "low_contrast":
                    summary_html += f"<li>低对比度: {issue_details['value']:.1f}</li>"
                elif issue_type == "low_sharpness":
                    summary_html += f"<li>低锐度: {issue_details['value']:.1f}</li>"
            summary_html += "</ul>"
        
        # 添加处理详情
        if "processing_details" in result_data:
            summary_html += "<p><b>处理详情:</b></p><ul>"
            processing_details = result_data["processing_details"]
            
            if "black_borders" in processing_details:
                borders = processing_details["black_borders"]["borders_removed"]
                summary_html += f"<li>已裁剪黑边: 上={borders[0]}px, 右={borders[1]}px, 下={borders[2]}px, 左={borders[3]}px</li>"
            
            if "skew_correction" in processing_details:
                angle = processing_details["skew_correction"]["angle"]
                user_confirmed = processing_details["skew_correction"].get("user_confirmed")
                if user_confirmed == True:
                    summary_html += f"<li>已校正倾斜: {angle:.2f}度 (用户确认)</li>"
                elif user_confirmed == False:
                    summary_html += f"<li>未校正倾斜: {angle:.2f}度 (用户拒绝)</li>"
                else:
                    summary_html += f"<li>已校正倾斜: {angle:.2f}度 (自动)</li>"
            
            if "contrast" in processing_details:
                summary_html += f"<li>已增强对比度: 使用{processing_details['contrast']['method']}</li>"
            
            if "sharpness" in processing_details:
                summary_html += f"<li>已增强锐度: 使用{processing_details['sharpness']['method']}</li>"
                
            summary_html += "</ul>"
        
        # 添加修复路径信息
        if "fixed_path" in result_data:
            summary_html += f"<p><b>修复后的图像已保存到:</b> {result_data['fixed_path']}</p>"
        
        # 更新摘要文本
        self.summary_text.setHtml(summary_html)


class OCRDialog(QDialog):
    """OCR文字识别对话框"""
    
    def __init__(self, parent=None):
        """
        初始化OCR对话框
        
        Args:
            parent: 父窗口
        """
        super().__init__(parent)
        self.parent = parent
        self.initUI()
        
        # OCR处理线程
        self.ocr_thread = None
        
        # 记录日志
        if hasattr(parent, 'logger'):
            self.logger = parent.logger
            self.logger.info("打开OCR文字识别对话框")
    
    def initUI(self):
        """初始化界面"""
        self.setWindowTitle("OCR文字识别")
        self.setMinimumSize(800, 600)
        
        layout = QVBoxLayout(self)
        
        # 文件选择区域
        file_group = QGroupBox("文件选择")
        file_layout = QHBoxLayout()
        
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setReadOnly(True)
        file_layout.addWidget(self.file_path_edit)
        
        self.browse_file_btn = QPushButton("选择图像文件")
        self.browse_file_btn.clicked.connect(self.browse_file)
        file_layout.addWidget(self.browse_file_btn)
        
        self.browse_folder_btn = QPushButton("选择图像文件夹")
        self.browse_folder_btn.clicked.connect(self.browse_folder)
        file_layout.addWidget(self.browse_folder_btn)
        
        file_group.setLayout(file_layout)
        layout.addWidget(file_group)
        
        # OCR选项区域
        options_group = QGroupBox("OCR选项")
        options_layout = QGridLayout()
        
        # 语言选择
        self.language_label = QLabel("识别语言:")
        options_layout.addWidget(self.language_label, 0, 0)
        
        self.language_combo = QComboBox()
        self.language_combo.addItems(["中文简体", "中文繁体", "英文", "日文", "韩文", "自动检测"])
        options_layout.addWidget(self.language_combo, 0, 1)
        
        # 预处理选项
        self.preprocess_label = QLabel("图像预处理:")
        options_layout.addWidget(self.preprocess_label, 1, 0)
        
        self.preprocess_combo = QComboBox()
        self.preprocess_combo.addItems(["无", "二值化", "自适应二值化", "高斯模糊", "锐化", "对比度增强", "手写体优化", "数字手写体优化"])
        options_layout.addWidget(self.preprocess_combo, 1, 1)
        
        # 识别模式
        self.mode_label = QLabel("识别模式:")
        options_layout.addWidget(self.mode_label, 2, 0)
        
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["精确模式", "快速模式", "手写体模式"])
        options_layout.addWidget(self.mode_combo, 2, 1)
        
        # 页面分割模式
        self.psm_label = QLabel("页面分割模式:")
        options_layout.addWidget(self.psm_label, 3, 0)
        
        self.psm_combo = QComboBox()
        self.psm_combo.addItems([
            "自动", "单列文本", "单个字符", "垂直文本", "块文本", 
            "单行文本", "单词", "单个字符块", "稀疏文本"
        ])
        options_layout.addWidget(self.psm_combo, 3, 1)
        
        options_group.setLayout(options_layout)
        layout.addWidget(options_group)
        
        # 识别结果区域
        results_group = QGroupBox("识别结果 (可编辑)")
        results_layout = QVBoxLayout()
        
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(False)  # 设置为可编辑
        self.result_text.setPlaceholderText("识别结果将显示在这里，您可以直接编辑修正识别错误")
        results_layout.addWidget(self.result_text)
        
        results_group.setLayout(results_layout)
        layout.addWidget(results_group)
        
        # 按钮区域
        button_layout = QHBoxLayout()
        
        self.start_btn = QPushButton("开始识别")
        self.start_btn.clicked.connect(self.start_ocr)
        button_layout.addWidget(self.start_btn)
        
        self.cancel_btn = QPushButton("取消识别")
        self.cancel_btn.clicked.connect(self.cancel_ocr)
        self.cancel_btn.setEnabled(False)  # 初始状态下禁用
        button_layout.addWidget(self.cancel_btn)
        
        self.copy_btn = QPushButton("复制结果")
        self.copy_btn.clicked.connect(self.copy_result)
        button_layout.addWidget(self.copy_btn)
        
        self.save_btn = QPushButton("保存结果")
        self.save_btn.clicked.connect(self.save_result)
        button_layout.addWidget(self.save_btn)
        
        self.close_btn = QPushButton("关闭")
        self.close_btn.clicked.connect(self.accept)
        button_layout.addWidget(self.close_btn)
        
        layout.addLayout(button_layout)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)
        
        # 添加状态提示标签
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: blue;")
        layout.addWidget(self.status_label)
    
    def browse_file(self):
        """浏览并选择图像文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图像文件", "", 
            "图像文件 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff);;所有文件 (*)"
        )
        
        if file_path:
            self.file_path_edit.setText(file_path)
            
            # 记录日志
            if hasattr(self, 'logger'):
                self.logger.info(f"选择OCR图像文件: {file_path}")
    
    def browse_folder(self):
        """浏览并选择图像文件夹"""
        folder_path = QFileDialog.getExistingDirectory(self, "选择图像文件夹")
        
        if folder_path:
            self.file_path_edit.setText(folder_path)
            
            # 记录日志
            if hasattr(self, 'logger'):
                self.logger.info(f"选择OCR图像文件夹: {folder_path}")
    
    def start_ocr(self):
        """开始OCR识别"""
        path = self.file_path_edit.text()
        if not path:
            QMessageBox.warning(self, "输入错误", "请先选择图像文件或文件夹")
            return
        
        # 获取OCR选项
        language = self.language_combo.currentText()
        preprocess = self.preprocess_combo.currentText()
        mode = self.mode_combo.currentText()
        psm = self.psm_combo.currentIndex()
        
        # 添加特定模式的提示信息
        if preprocess == "数字手写体优化":
            self.status_label.setText("数字手写体优化模式：专为识别手写数字和符号设计，适用于表格、发票等数字密集型文档")
        elif preprocess == "手写体优化":
            self.status_label.setText("手写体优化模式：针对一般手写文本进行了优化，提高手写体识别率")
        else:
            self.status_label.setText("开始OCR识别...")
        
        # 记录日志
        if hasattr(self, 'logger'):
            self.logger.info(f"开始OCR识别，语言: {language}, 预处理: {preprocess}, 模式: {mode}")
        
        # 禁用按钮
            self.logger.info(f"OCR识别完成，识别文本长度: {len(result)}")
    
    def handle_ocr_error(self, error):
        """处理OCR错误"""
        QMessageBox.critical(self, "OCR错误", f"识别过程中出错:\n{error}")
        
        # 记录日志
        if hasattr(self, 'logger'):
            self.logger.error(f"OCR识别错误: {error}")
    
    def copy_result(self):
        """复制结果到剪贴板"""
        text = self.result_text.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            QMessageBox.information(self, "复制成功", "识别结果已复制到剪贴板")
            
            # 记录日志
            if hasattr(self, 'logger'):
                self.logger.info("OCR识别结果已复制到剪贴板")
    
    def save_result(self):
        """保存结果到文件"""
        text = self.result_text.toPlainText()
        if not text:
            QMessageBox.warning(self, "保存错误", "没有可保存的识别结果")
            return
        
        filename, _ = QFileDialog.getSaveFileName(
            self, "保存识别结果", 
            f"OCR_Result_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            "文本文件 (*.txt);;所有文件 (*)"
        )
        
        if not filename:
            return
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(text)
            
            QMessageBox.information(self, "保存成功", f"识别结果已保存到:\n{filename}")
            
            # 记录日志
            if hasattr(self, 'logger'):
                self.logger.info(f"OCR识别结果已保存到: {filename}")
        except Exception as e:
            QMessageBox.critical(self, "保存错误", f"保存文件时出错:\n{str(e)}")
            
            # 记录日志
            if hasattr(self, 'logger'):
                self.logger.error(f"保存OCR结果出错: {str(e)}")


class OCRThread(QThread):
    """OCR处理线程"""
    
    progress_updated = pyqtSignal(int, int)
    result_ready = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    
    def __init__(self, path, language, preprocess, mode, psm):
        """
        初始化OCR线程
        
        Args:
            path: 图像文件或文件夹路径
            language: 识别语言
            preprocess: 预处理方式
            mode: 识别模式
            psm: 页面分割模式
        """
        super().__init__()
        self.path = path
        self.language = language
        self.preprocess = preprocess
        self.mode = mode
        self.psm = psm
        self.is_running = True
    
    def run(self):
        """线程执行函数"""
        try:
            import pytesseract
            from PIL import Image, ImageFilter, ImageEnhance, ImageOps
            import numpy as np
            import cv2
            
            # 设置Tesseract路径（如果安装在默认位置之外）
            # 请根据实际安装路径修改
            tesseract_path = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
            
            # 验证Tesseract安装
            try:
                tesseract_version = pytesseract.get_tesseract_version()
                print(f"Tesseract版本: {tesseract_version}")
                print(f"Tesseract路径: {pytesseract.pytesseract.tesseract_cmd}")
                print(f"可用语言: {pytesseract.get_languages()}")
                self.result_ready.emit(f"Tesseract已正确安装!\n版本: {tesseract_version}\n路径: {tesseract_path}\n可用语言: {pytesseract.get_languages()}\n\n开始识别...")
            except Exception as e:
                error_msg = f"Tesseract验证失败: {str(e)}\n请检查Tesseract是否正确安装，以及路径设置是否正确。"
                print(error_msg)
                self.error_occurred.emit(error_msg)
                return
            
            # 设置语言
            lang_map = {
                "中文简体": "chi_sim",
                "中文繁体": "chi_tra",
                "英文": "eng",
                "日文": "jpn",
                "韩文": "kor",
                "自动检测": "osd"
            }
            lang = lang_map.get(self.language, "eng")
            
            # 设置页面分割模式
            psm = self.psm + 3  # 根据下拉框索引调整
            
            # 设置识别配置
            config = f'--psm {psm}'
            if self.mode == "快速模式":
                config += ' --oem 0'  # 使用传统引擎，速度更快
            elif self.mode == "手写体模式":
                # 使用LSTM引擎，针对手写体进行优化
                config += ' --oem 1'
                
                # 对中文手写体的特殊处理
                if lang == "chi_sim" or lang == "chi_tra":
                    # 覆盖PSM设置，使用单行文本模式
                    config = '--psm 6'
                    # 保留字符间空格，对中文手写体有帮助
                    config += ' -c preserve_interword_spaces=1'
                    # 设置白名单字符，减少错误识别
                    config += ' -c tessedit_char_whitelist="一二三四五六七八九十百千万亿零壹贰叁肆伍陆柒捌玖拾佰仟萬億元角分整人民币￥$,.0123456789"'
                    # 提高字符识别可信度阈值
                    config += ' -c tessedit_char_blacklist="|~`^_[](){}<>:;/\'\\"'
                    # 降低识别可信度阈值，增加识别率
                    config += ' --tessdata-dir "C:\\Program Files\\Tesseract-OCR\\tessdata"'
                else:
                    # 对英文和其他语言的手写体优化
                    config = '--psm 6 --oem 1'
            else:
                config += ' --oem 1'  # 使用LSTM引擎，更准确
            
            if os.path.isfile(self.path):
                # 处理单个文件
                result = self.process_image(self.path, lang, config)
                self.progress_updated.emit(1, 1)
                self.result_ready.emit(result)
            else:
                # 处理文件夹
                image_files = []
                for root, _, files in os.walk(self.path):
                    for file in files:
                        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')):
                            image_files.append(os.path.join(root, file))
                
                if not image_files:
                    self.error_occurred.emit("所选文件夹中没有找到图像文件")
                    return
                
                all_results = []
                for i, img_path in enumerate(image_files):
                    if not self.is_running:
                        break
                    
                    try:
                        result = self.process_image(img_path, lang, config)
                        all_results.append(f"[文件: {os.path.basename(img_path)}]\n{result}\n\n")
                    except Exception as e:
                        all_results.append(f"[文件: {os.path.basename(img_path)}]\n处理出错: {str(e)}\n\n")
                    
                    self.progress_updated.emit(i + 1, len(image_files))
                
                self.result_ready.emit("".join(all_results))
        
        except ImportError:
            self.error_occurred.emit("未安装pytesseract或PIL库，请先安装这些依赖")
        except Exception as e:
            self.error_occurred.emit(str(e))
    
    def process_image(self, image_path, lang, config):
        """
        处理单个图像
        
        Args:
            image_path: 图像路径
            lang: 识别语言
            config: OCR配置
            
        Returns:
            str: 识别结果
        """
        import pytesseract
        from PIL import Image, ImageFilter, ImageEnhance, ImageOps
        import numpy as np
        import cv2
        
        # 打开图像
        image = Image.open(image_path)
        
        # 高级预处理
        if self.preprocess == "二值化":
            # 转换为灰度
            image = image.convert('L')
            # 应用阈值
            image = image.point(lambda x: 0 if x < 128 else 255, '1')
        elif self.preprocess == "自适应二值化":
            # 使用OpenCV的自适应二值化
            img_cv = cv2.imread(image_path)
            img_gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
            img_blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
            img_thresh = cv2.adaptiveThreshold(
                img_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, 2
            )
            # 转回PIL图像
            image = Image.fromarray(img_thresh)
        elif self.preprocess == "高斯模糊":
            image = image.filter(ImageFilter.GaussianBlur(radius=1))
        elif self.preprocess == "锐化":
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(2.0)
        elif self.preprocess == "对比度增强":
            # 增强对比度
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(2.0)
            # 增强亮度
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(1.5)
        elif self.preprocess == "手写体优化":
            # 手写体专用优化 - 改进版本
            # 1. 转换为OpenCV格式
            img_cv = cv2.imread(image_path)
            # 2. 转为灰度
            img_gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
            
            # 3. 应用双边滤波，保留边缘的同时减少噪点
            img_filtered = cv2.bilateralFilter(img_gray, 9, 75, 75)
            
            # 4. 自适应直方图均衡化，增强对比度
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            img_clahe = clahe.apply(img_filtered)
            
            # 5. 使用自适应阈值进行二值化，更适合不同光照条件下的手写体
            img_thresh = cv2.adaptiveThreshold(
                img_clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, 2
            )
            
            # 6. 形态学操作 - 开运算，去除小噪点
            kernel = np.ones((2, 2), np.uint8)
            img_opened = cv2.morphologyEx(img_thresh, cv2.MORPH_OPEN, kernel)
            
            # 7. 形态学操作 - 闭运算，连接断开的笔画
            kernel = np.ones((2, 2), np.uint8)
            img_closed = cv2.morphologyEx(img_opened, cv2.MORPH_CLOSE, kernel)
            
            # 8. 转回PIL图像
            image = Image.fromarray(img_closed)
        elif self.preprocess == "数字手写体优化":
            # 数字手写体专用优化
            # 1. 转换为OpenCV格式
            img_cv = cv2.imread(image_path)
            # 2. 转为灰度
            img_gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
            
            # 3. 应用中值滤波，去除椒盐噪声，保留边缘
            img_median = cv2.medianBlur(img_gray, 3)
            
            # 4. 增强对比度
            img_norm = cv2.normalize(img_median, None, 0, 255, cv2.NORM_MINMAX)
            
            # 5. 使用Otsu阈值法进行二值化，更适合数字手写体
            _, img_thresh = cv2.threshold(img_norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # 6. 形态学操作 - 膨胀，加粗数字笔画
            kernel = np.ones((2, 2), np.uint8)
            img_dilated = cv2.dilate(img_thresh, kernel, iterations=1)
            
            # 7. 形态学操作 - 闭运算，连接断开的笔画
            kernel = np.ones((3, 3), np.uint8)
            img_closed = cv2.morphologyEx(img_dilated, cv2.MORPH_CLOSE, kernel)
            
            # 8. 反转颜色（黑底白字变为白底黑字）
            img_final = cv2.bitwise_not(img_closed)
            
            # 9. 转回PIL图像
            image = Image.fromarray(img_final)
        
        # 倾斜校正（对所有预处理模式）
        try:
            # 转换为OpenCV格式
            if isinstance(image, Image.Image):
                img_cv = np.array(image)
                if len(img_cv.shape) == 2:  # 灰度图像
                    img_cv_gray = img_cv
                else:  # 彩色图像
                    img_cv_gray = cv2.cvtColor(img_cv, cv2.COLOR_RGB2GRAY)
            else:
                img_cv_gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
                
            # 检测并校正倾斜
            coords = np.column_stack(np.where(img_cv_gray > 0))
            angle = cv2.minAreaRect(coords)[-1]
            
            # 角度调整
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
                
            # 如果倾斜角度超过0.5度，则进行校正
            if abs(angle) > 0.5:
                (h, w) = img_cv.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(
                    img_cv, M, (w, h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE
                )
                
                # 转回PIL图像
                if len(img_cv.shape) == 2:  # 灰度图像
                    image = Image.fromarray(rotated)
                else:  # 彩色图像
                    image = Image.fromarray(cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB))
        except Exception as e:
            print(f"倾斜校正失败: {str(e)}")
        
        # 执行OCR
        text = pytesseract.image_to_string(image, lang=lang, config=config)
        
        # 简单的后处理（去除多余的空行和空格）
        text = "\n".join([line.strip() for line in text.split("\n") if line.strip()])
        
        return text
    
    def cancel(self):
        """取消处理"""
        self.is_running = False


# 如果直接运行此文件，则启动GUI
if __name__ == "__main__":
    try:
        app = QApplication(sys.argv)
        window = MainWindow()
        window.show()
        sys.exit(app.exec_())
    except Exception as e:
        import traceback
        error_msg = f"发生错误: {str(e)}\n\n{traceback.format_exc()}"
        print(error_msg)
        
        # 尝试显示错误对话框
        try:
            from PyQt5.QtWidgets import QMessageBox
            msg_box = QMessageBox()
            msg_box.setIcon(QMessageBox.Critical)
            msg_box.setWindowTitle("程序错误")
            msg_box.setText("程序发生错误")
            msg_box.setDetailedText(error_msg)
            msg_box.exec_()
        except:
            pass
            
        # 将错误写入文件
        with open("error_log.txt", "w", encoding="utf-8") as f:
            f.write(error_msg) 