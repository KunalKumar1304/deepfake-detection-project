from setuptools import setup, find_packages

setup(
    name="deepfake_detection",
    version="1.0.0",
    author="Your Name",
    description="Production-grade deepfake video detection system",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0","torchvision>=0.15.0","timm>=0.9.0",
        "opencv-python>=4.8.0","facenet-pytorch>=2.5.3",
        "numpy>=1.24.0","pandas>=2.0.0","scikit-learn>=1.3.0",
        "albumentations>=1.3.0","pyyaml>=6.0","tqdm>=4.65.0",
    ],
)
