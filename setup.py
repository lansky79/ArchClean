from setuptools import setup, find_packages

setup(
    name="archclean",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "opencv-python",
        "numpy",
        "pillow",
        "scikit-image",
        "pyqt5",
    ],
    author="ArchClean Team",
    author_email="example@example.com",
    description="档案图像自动化质检工具",
    keywords="document, image, quality, inspection",
    python_requires=">=3.9",
) 