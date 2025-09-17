import sys
from pathlib import Path
import traceback
from PyQt5.QtWidgets import QApplication, QMessageBox, QFileDialog, QProgressDialog, QTableWidgetItem
import os
import cv2

# 添加父目录到sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from archclean.core.image_processor import ImageProcessor

def test_batch_process():
    try:
        # 创建处理器
        processor = ImageProcessor()
        
        # 设置输入和输出目录
        input_dir = "C:/path/to/input/dir"  # 替换为实际的输入目录
        output_dir = "C:/path/to/output/dir"  # 替换为实际的输出目录
        
        # 执行批处理
        result = processor.batch_process(
            input_dir,
            output_dir=output_dir,
            report_path=None,
            preview_callback=None
        )
        
        # 打印结果
        print("批处理成功!")
        print(f"处理了 {result['summary']['processed']} 个文件")
        print(f"有问题的文件: {result['summary']['with_issues']}")
        
    except Exception as e:
        error_msg = f"批处理出错: {str(e)}\n\n{traceback.format_exc()}"
        print(error_msg)
        
        # 将错误写入文件
        with open("batch_error.txt", "w", encoding="utf-8") as f:
            f.write(error_msg)
        
        # 显示错误对话框
        app = QApplication(sys.argv)
        msg_box = QMessageBox()
        msg_box.setIcon(QMessageBox.Critical)
        msg_box.setWindowTitle("批处理错误")
        msg_box.setText("批处理过程中发生错误")
        msg_box.setDetailedText(error_msg)
        msg_box.exec_()

def process_batch():
    """批量处理图像"""
    try:
        # 选择输入目录
        input_dir = QFileDialog.getExistingDirectory(None, "选择输入目录")
        if not input_dir:
            return
        
        # 选择输出目录
        output_dir = QFileDialog.getExistingDirectory(None, "选择输出文件夹")
        if not output_dir:
            return
        
        # 获取图像文件列表
        image_files = []
        for root, _, files in os.walk(input_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')):
                    image_files.append(os.path.join(root, file))
        
        if not image_files:
            QMessageBox.warning(None, "无图像文件", "所选文件夹中没有找到图像文件")
            return
        
        # 创建进度对话框
        progress = QProgressDialog("处理图像中...", "取消", 0, len(image_files), None)
        progress.setWindowTitle("批量处理")
        progress.setWindowModality(Qt.WindowModal)
        progress.show()
        
        # 处理结果
        results = []
        issues_count = 0
        fixed_count = 0
        
        # 处理每个图像
        for i, image_path in enumerate(image_files):
            if progress.wasCanceled():
                break
            
            # 更新进度
            progress.setValue(i)
            progress.setLabelText(f"正在处理: {os.path.basename(image_path)}")
            QApplication.processEvents()
            
            try:
                # 处理单个图像
                result = ImageProcessor().process_image(
                    image_path,
                    preview_callback=None  # 批处理时不使用预览
                )
                
                # 保存修复后的图像
                if result["success"] and result["has_issues"] and result["fixed_image"] is not None:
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
                
                # 统计问题
                if result["has_issues"]:
                    issues_count += 1
                
                # 添加到结果列表
                results.append(result)
                
                # 添加到结果表格
                add_result_to_table(result)
                
            except Exception as e:
                print(f"处理图像 {image_path} 时出错: {str(e)}")
        
        # 关闭进度对话框
        progress.setValue(len(image_files))
        
        # 更新摘要
        update_summary(results, issues_count, fixed_count)
        
        # 显示完成消息
        QMessageBox.information(None, "批处理完成", f"已处理 {len(results)} 个图像\n有问题: {issues_count}\n已修复: {fixed_count}")
        
    except Exception as e:
        QMessageBox.critical(None, "批处理错误", f"批处理过程中发生错误:\n{str(e)}")
        print(f"批处理错误: {str(e)}")
        traceback.print_exc()

def add_result_to_table(result):
    """将处理结果添加到表格"""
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

def update_summary(results, issues_count, fixed_count):
    """更新摘要信息"""
    total = len(results)
    
    # 统计问题类型
    issue_types = {
        "black_borders": 0,
        "skew": 0,
        "low_resolution": 0,
        "low_contrast": 0,
        "low_sharpness": 0
    }
    
    for result in results:
        if result["has_issues"]:
            for issue_type in result["quality_issues"]:
                if issue_type in issue_types:
                    issue_types[issue_type] += 1
    
    # 构建HTML摘要
    summary_html = f"""
    <h2>批处理结果摘要</h2>
    <p><b>总计处理图像:</b> {total}</p>
    <p><b>存在问题:</b> {issues_count} ({100*issues_count/total:.1f}%)</p>
    <p><b>已修复:</b> {fixed_count} ({100*fixed_count/total:.1f}%)</p>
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

if __name__ == "__main__":
    test_batch_process()
