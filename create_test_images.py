#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import numpy as np
import cv2

# 创建测试图片目录
os.makedirs("test_images", exist_ok=True)

# 生成一个纯色图像
def create_solid_image(filename, width, height, color):
    img = np.ones((height, width, 3), dtype=np.uint8)
    img[:] = color
    cv2.imwrite(filename, img)
    print(f"已创建图片: {filename}")

# 生成一个带有文字的图像
def create_text_image(filename, width, height, text, bg_color=(255, 255, 255), text_color=(0, 0, 0)):
    img = np.ones((height, width, 3), dtype=np.uint8)
    img[:] = bg_color
    
    # 添加文字
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1
    thickness = 2
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    
    # 计算文字位置，使其居中
    x = (width - text_size[0]) // 2
    y = (height + text_size[1]) // 2
    
    cv2.putText(img, text, (x, y), font, font_scale, text_color, thickness)
    cv2.imwrite(filename, img)
    print(f"已创建图片: {filename}")

# 生成一个带有黑边的图像
def create_bordered_image(filename, width, height, border_size=30):
    img = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    # 添加黑边
    img[:border_size, :] = 0  # 上边
    img[-border_size:, :] = 0  # 下边
    img[:, :border_size] = 0  # 左边
    img[:, -border_size:] = 0  # 右边
    
    # 添加一些文字
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "带有黑边的图像", (width//4, height//2), font, 1, (0, 0, 0), 2)
    
    cv2.imwrite(filename, img)
    print(f"已创建图片: {filename}")

# 生成一个倾斜的图像
def create_skewed_image(filename, width, height, angle=10):
    img = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    # 添加一些文字
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "这是一个倾斜的文档", (width//6, height//2), font, 1, (0, 0, 0), 2)
    
    # 添加一些线条，模拟文档
    cv2.line(img, (width//6, height//3), (width*5//6, height//3), (0, 0, 0), 2)
    cv2.line(img, (width//6, height*2//3), (width*5//6, height*2//3), (0, 0, 0), 2)
    
    # 旋转图像
    center = (width // 2, height // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, rotation_matrix, (width, height), 
                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, 
                             borderValue=(0, 0, 0))
    
    cv2.imwrite(filename, rotated)
    print(f"已创建图片: {filename}")

# 生成一个低对比度的图像
def create_low_contrast_image(filename, width, height):
    img = np.ones((height, width, 3), dtype=np.uint8) * 128
    
    # 添加一些低对比度的文字
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "低对比度文本", (width//6, height//2), font, 1, (100, 100, 100), 2)
    
    cv2.imwrite(filename, img)
    print(f"已创建图片: {filename}")

# 创建各种测试图片
create_solid_image("test_images/white.jpg", 800, 600, (255, 255, 255))
create_solid_image("test_images/black.jpg", 800, 600, (0, 0, 0))
create_text_image("test_images/normal_text.jpg", 800, 600, "正常文档示例")
create_bordered_image("test_images/black_border.jpg", 800, 600, 50)
create_skewed_image("test_images/skewed.jpg", 800, 600, 5)
create_low_contrast_image("test_images/low_contrast.jpg", 800, 600)

print("所有测试图片已创建完成！") 