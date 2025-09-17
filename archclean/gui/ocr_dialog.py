#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
OCR文字识别对话框模块
"""

import os
import datetime
import sys
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, QLineEdit, 
    QPushButton, QComboBox, QTextEdit, QProgressBar, QFileDialog, 
    QMessageBox, QApplication
)
from PyQt5.QtCore import QThread, pyqtSignal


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
        options_layout = QHBoxLayout()
        
        # 语言选择
        self.language_label = QLabel("识别语言:")
        options_layout.addWidget(self.language_label)
        
        self.language_combo = QComboBox()
        self.language_combo.addItems(["中文简体", "中文繁体", "英文", "日文", "韩文", "自动检测"])
        options_layout.addWidget(self.language_combo)
        
        # 预处理选项
        self.preprocess_label = QLabel("图像预处理:")
        options_layout.addWidget(self.preprocess_label)
        
        self.preprocess_combo = QComboBox()
        self.preprocess_combo.addItems(["无", "二值化", "自适应二值化", "高斯模糊", "锐化", "对比度增强", "手写体优化", "数字手写体优化"])
        options_layout.addWidget(self.preprocess_combo)
        
        # 识别模式
        self.mode_label = QLabel("识别模式:")
        options_layout.addWidget(self.mode_label)
        
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["精确模式", "快速模式", "手写体模式"])
        options_layout.addWidget(self.mode_combo)
        
        # 页面分割模式
        self.psm_label = QLabel("页面分割模式:")
        options_layout.addWidget(self.psm_label)
        
        self.psm_combo = QComboBox()
        self.psm_combo.addItems([
            "自动", "单列文本", "单个字符", "垂直文本", "块文本", 
            "单行文本", "单词", "单个字符块", "稀疏文本"
        ])
        options_layout.addWidget(self.psm_combo)
        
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
        self.start_btn.setEnabled(False)
        self.browse_file_btn.setEnabled(False)
        self.browse_folder_btn.setEnabled(False)
        # 启用取消按钮
        self.cancel_btn.setEnabled(True)
        
        # 清空结果
        self.result_text.clear()
        
        # 创建OCR线程
        from archclean.gui.main_window import OCRThread
        self.ocr_thread = OCRThread(path, language, preprocess, mode, psm)
        self.ocr_thread.progress_updated.connect(self.update_progress)
        self.ocr_thread.result_ready.connect(self.handle_ocr_result)
        self.ocr_thread.finished.connect(self.ocr_finished)
        self.ocr_thread.error_occurred.connect(self.handle_ocr_error)
        
        # 启动线程
        self.ocr_thread.start()
    
    def cancel_ocr(self):
        """取消OCR识别"""
        if hasattr(self, 'ocr_thread') and self.ocr_thread.isRunning():
            # 记录日志
            if hasattr(self, 'logger'):
                self.logger.info("用户取消OCR识别")
            
            # 调用线程的取消方法
            self.ocr_thread.cancel()
            
            # 更新UI
            self.progress_bar.setValue(0)
            self.result_text.setPlainText("OCR识别已取消")
            
            # 禁用取消按钮
            self.cancel_btn.setEnabled(False)
            
            # 重新启用其他按钮
            self.start_btn.setEnabled(True)
            self.browse_file_btn.setEnabled(True)
            self.browse_folder_btn.setEnabled(True)
    
    def ocr_finished(self):
        """OCR完成后的处理"""
        # 重新启用按钮
        self.start_btn.setEnabled(True)
        self.browse_file_btn.setEnabled(True)
        self.browse_folder_btn.setEnabled(True)
        # 禁用取消按钮
        self.cancel_btn.setEnabled(False)
    
    def update_progress(self, current, total):
        """更新进度条"""
        progress = int(current / total * 100) if total > 0 else 0
        self.progress_bar.setValue(progress)
    
    def handle_ocr_result(self, result):
        """处理OCR结果"""
        self.result_text.setPlainText(result)
        
        # 添加编辑提示
        if self.preprocess_combo.currentText() == "数字手写体优化":
            self.status_label.setText("数字手写体识别完成，识别结果已过滤为仅保留数字和常用符号")
        elif "手写体模式" in self.mode_combo.currentText() or "手写体优化" in self.preprocess_combo.currentText():
            self.status_label.setText("手写体识别完成，您可以直接编辑修正识别错误")
        else:
            self.status_label.setText("识别完成，您可以直接编辑修正识别错误")
        
        # 记录日志
        if hasattr(self, 'logger'):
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