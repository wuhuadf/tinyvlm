from setuptools import find_packages, setup

setup(
    name="tinyvlm",
    version="0.1.0",
    description="A minimal, hackable vision-language model.",
    author="Huadong Wu",
    python_requires=">=3.9",
    packages=find_packages(exclude=["tests", "scripts", "examples"]),
    install_requires=[
        "torch>=2.2",
        "torchvision>=0.17",
        "sentencepiece>=0.2.0",
        "pillow>=10",
        "numpy>=1.24",
        "pyyaml>=6",
        "tqdm>=4.65",
    ],
)
