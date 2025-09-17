# ArchClean - 档案图像自动化质检工具

ArchClean是一个专为档案数字化设计的图像质量检测和修复工具，可以自动识别和修复扫描图像中的常见问题。

## 功能特点

- **黑边检测与裁剪**：自动检测和裁剪扫描图像中的黑边
- **倾斜检测与校正**：检测图像倾斜角度并自动校正
- **分辨率检测**：评估图像DPI是否满足要求
- **对比度检测**：检测图像对比度是否足够
- **锐度检测**：检测图像是否清晰
- **批量处理**：支持批量处理大量图像文件
- **HTML报告**：生成详细的质检报告
- **图形界面**：提供友好的图形用户界面

## 安装要求

- Python 3.6+
- OpenCV 4.x
- NumPy
- PyQt5 (GUI界面)

## 安装方法

1. 克隆仓库:
```
git clone https://github.com/yourusername/archclean.git
cd archclean
```

2. 创建并激活虚拟环境:
```
# 使用venv
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

# 或使用Conda
conda create -n archclean python=3.8
conda activate archclean
```

3. 安装依赖:
```
pip install -r requirements.txt
```

## 使用方法

### 图形界面

启动图形界面:
```
python -m archclean --gui
```

### 命令行

处理单个文件:
```
python -m archclean --input path/to/image.jpg --output path/to/output/dir
```

批量处理目录:
```
python -m archclean --input path/to/images/dir --output path/to/output/dir --report report.html
```

### 命令行参数

```
usage: __main__.py [-h] [--gui] [--input INPUT] [--output OUTPUT]
                   [--report REPORT] [--border-threshold BORDER_THRESHOLD]
                   [--min-border-width MIN_BORDER_WIDTH]
                   [--skew-angle-threshold SKEW_ANGLE_THRESHOLD]
                   [--hough-threshold HOUGH_THRESHOLD] [--min-dpi MIN_DPI]
                   [--min-contrast MIN_CONTRAST]
                   [--min-sharpness MIN_SHARPNESS]

ArchClean - 档案图像自动化质检工具

optional arguments:
  -h, --help            show this help message and exit
  --gui                 启动图形界面 (default: False)
  --input INPUT         输入文件或目录路径 (default: None)
  --output OUTPUT       输出目录路径 (default: None)
  --report REPORT       报告保存路径 (default: None)
  --border-threshold BORDER_THRESHOLD
                        黑边检测阈值 (default: 20)
  --min-border-width MIN_BORDER_WIDTH
                        最小黑边宽度 (default: 10)
  --skew-angle-threshold SKEW_ANGLE_THRESHOLD
                        倾斜角度阈值(度) (default: 1.0)
  --hough-threshold HOUGH_THRESHOLD
                        Hough变换阈值 (default: 100)
  --min-dpi MIN_DPI     最小DPI要求 (default: 200)
  --min-contrast MIN_CONTRAST
                        最小对比度要求 (default: 40)
  --min-sharpness MIN_SHARPNESS
                        最小锐度要求 (default: 50)
```

## 示例

### 检测和修复黑边

```
python -m archclean --input scanned_doc.jpg --output fixed/ --border-threshold 15 --min-border-width 5
```

### 检测和修复倾斜

```
python -m archclean --input skewed_doc.jpg --output fixed/ --skew-angle-threshold 0.5
```

### 批量处理并生成报告

```
python -m archclean --input scanned_docs/ --output fixed_docs/ --report quality_report.html
```

## 项目结构

```
archclean/
├── __init__.py
├── __main__.py
├── core/
│   ├── __init__.py
│   └── image_processor.py
└── gui/
    ├── __init__.py
    └── main_window.py
```

## 许可证

本项目采用MIT许可证。详见LICENSE文件。 