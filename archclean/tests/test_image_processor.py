import unittest
import os
import sys
import cv2
import numpy as np
import tempfile
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from archclean.core.image_processor import ImageProcessor


class TestImageProcessor(unittest.TestCase):
    """测试图像处理核心类"""
    
    def setUp(self):
        """测试前的准备工作"""
        self.processor = ImageProcessor()
        self.temp_dir = tempfile.TemporaryDirectory()
        
        # 创建测试图像
        self.create_test_images()
    
    def tearDown(self):
        """测试后的清理工作"""
        self.temp_dir.cleanup()
    
    def create_test_images(self):
        """创建用于测试的图像"""
        # 1. 带黑边的图像
        black_border_img = np.ones((600, 800, 3), dtype=np.uint8) * 255  # 白色背景
        black_border_img[:50, :, :] = 0  # 上边黑边
        black_border_img[-50:, :, :] = 0  # 下边黑边
        black_border_img[:, :50, :] = 0  # 左边黑边
        black_border_img[:, -50:, :] = 0  # 右边黑边
        # 在中间绘制一些文本，模拟文档
        cv2.putText(black_border_img, "Test Document", (200, 300), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        self.black_border_path = os.path.join(self.temp_dir.name, "black_border.png")
        cv2.imwrite(self.black_border_path, black_border_img)
        
        # 2. 倾斜的图像
        skewed_img = np.ones((600, 800, 3), dtype=np.uint8) * 255  # 白色背景
        # 绘制一些水平线，用于倾斜检测
        for i in range(100, 500, 50):
            cv2.line(skewed_img, (100, i), (700, i), (0, 0, 0), 2)
        # 旋转图像
        center = (skewed_img.shape[1] // 2, skewed_img.shape[0] // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, 5, 1.0)  # 5度倾斜
        skewed_img = cv2.warpAffine(skewed_img, rotation_matrix, 
                                   (skewed_img.shape[1], skewed_img.shape[0]))
        self.skewed_path = os.path.join(self.temp_dir.name, "skewed.png")
        cv2.imwrite(self.skewed_path, skewed_img)
        
        # 3. 低对比度图像
        low_contrast_img = np.ones((600, 800, 3), dtype=np.uint8) * 200  # 浅灰色背景
        # 添加一些浅色文本
        cv2.putText(low_contrast_img, "Low Contrast Text", (200, 300), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (150, 150, 150), 2)
        self.low_contrast_path = os.path.join(self.temp_dir.name, "low_contrast.png")
        cv2.imwrite(self.low_contrast_path, low_contrast_img)
        
        # 4. 模糊图像
        sharp_img = np.ones((600, 800, 3), dtype=np.uint8) * 255  # 白色背景
        cv2.putText(sharp_img, "Sharp Text", (200, 300), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        # 应用高斯模糊
        blurry_img = cv2.GaussianBlur(sharp_img, (15, 15), 5)
        self.blurry_path = os.path.join(self.temp_dir.name, "blurry.png")
        cv2.imwrite(self.blurry_path, blurry_img)
        
        # 5. 正常图像
        normal_img = np.ones((600, 800, 3), dtype=np.uint8) * 255  # 白色背景
        cv2.putText(normal_img, "Normal Document", (200, 300), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        self.normal_path = os.path.join(self.temp_dir.name, "normal.png")
        cv2.imwrite(self.normal_path, normal_img)
    
    def test_detect_black_borders(self):
        """测试黑边检测功能"""
        # 读取测试图像
        img = cv2.imread(self.black_border_path)
        
        # 检测黑边
        borders = self.processor.detect_black_borders(img)
        
        # 验证结果
        self.assertGreater(borders[0], 0, "应检测到上边黑边")
        self.assertGreater(borders[1], 0, "应检测到右边黑边")
        self.assertGreater(borders[2], 0, "应检测到下边黑边")
        self.assertGreater(borders[3], 0, "应检测到左边黑边")
        
        # 检测正常图像
        normal_img = cv2.imread(self.normal_path)
        normal_borders = self.processor.detect_black_borders(normal_img)
        
        # 验证结果
        self.assertEqual(sum(normal_borders), 0, "正常图像不应检测到黑边")
    
    def test_detect_skew(self):
        """测试倾斜检测功能"""
        # 读取倾斜图像
        img = cv2.imread(self.skewed_path)
        
        # 检测倾斜
        angle = self.processor.detect_skew(img)
        
        # 验证结果 - 允许一定误差
        self.assertGreater(abs(angle), 3, "应检测到倾斜")
        self.assertLess(abs(angle), 7, "倾斜角度应在预期范围内")
        
        # 检测正常图像
        normal_img = cv2.imread(self.normal_path)
        normal_angle = self.processor.detect_skew(normal_img)
        
        # 验证结果
        self.assertLess(abs(normal_angle), 1, "正常图像不应检测到明显倾斜")
    
    def test_calculate_contrast(self):
        """测试对比度计算功能"""
        # 读取低对比度图像
        low_img = cv2.imread(self.low_contrast_path)
        
        # 计算对比度
        low_contrast = self.processor.calculate_contrast(low_img)
        
        # 验证结果
        self.assertLess(low_contrast, self.processor.config["min_contrast"], 
                       "低对比度图像应被检测出")
        
        # 检测正常图像
        normal_img = cv2.imread(self.normal_path)
        normal_contrast = self.processor.calculate_contrast(normal_img)
        
        # 验证结果
        self.assertGreater(normal_contrast, low_contrast, 
                          "正常图像的对比度应高于低对比度图像")
    
    def test_calculate_sharpness(self):
        """测试锐度计算功能"""
        # 读取模糊图像
        blurry_img = cv2.imread(self.blurry_path)
        
        # 计算锐度
        blurry_sharpness = self.processor.calculate_sharpness(blurry_img)
        
        # 验证结果
        self.assertLess(blurry_sharpness, self.processor.config["min_sharpness"], 
                       "模糊图像应被检测出")
        
        # 检测正常图像
        normal_img = cv2.imread(self.normal_path)
        normal_sharpness = self.processor.calculate_sharpness(normal_img)
        
        # 验证结果
        self.assertGreater(normal_sharpness, blurry_sharpness, 
                          "正常图像的锐度应高于模糊图像")
    
    def test_process_image(self):
        """测试单图像处理功能"""
        # 处理黑边图像
        result = self.processor.process_image(self.black_border_path)
        
        # 验证结果
        self.assertTrue(result["success"], "处理应成功完成")
        self.assertTrue(result["has_issues"], "应检测到问题")
        self.assertIn("black_borders", result["quality_issues"], "应检测到黑边问题")
        self.assertIsNotNone(result["fixed_image"], "应生成修复后的图像")
        
        # 处理正常图像
        normal_result = self.processor.process_image(self.normal_path)
        
        # 验证结果
        self.assertTrue(normal_result["success"], "处理应成功完成")
        self.assertFalse(normal_result["has_issues"], "不应检测到问题")
        self.assertEqual(len(normal_result["quality_issues"]), 0, "不应有任何质量问题")
        self.assertIsNone(normal_result["fixed_image"], "不应生成修复图像")
    
    def test_batch_process(self):
        """测试批量处理功能"""
        # 创建输出目录
        output_dir = os.path.join(self.temp_dir.name, "output")
        os.makedirs(output_dir, exist_ok=True)
        
        # 创建报告路径
        report_path = os.path.join(self.temp_dir.name, "report.html")
        
        # 批量处理
        result = self.processor.batch_process(
            self.temp_dir.name, 
            output_dir=output_dir,
            report_path=report_path
        )
        
        # 验证结果
        self.assertTrue(result["success"], "批处理应成功完成")
        self.assertEqual(result["summary"]["total"], 5, "应处理5个图像")
        self.assertEqual(result["summary"]["processed"], 5, "应成功处理5个图像")
        self.assertGreater(result["summary"]["with_issues"], 0, "应检测到至少一个有问题的图像")
        
        # 验证输出文件
        self.assertTrue(os.path.exists(report_path), "应生成报告文件")
        
        # 验证修复后的图像
        fixed_files = list(Path(output_dir).glob("*.png"))
        self.assertGreater(len(fixed_files), 0, "应生成至少一个修复后的图像")


if __name__ == "__main__":
    unittest.main() 