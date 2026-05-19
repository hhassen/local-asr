from setuptools import setup, find_packages

setup(
    name            = "transcriber",
    version         = "0.1.0",
    packages        = find_packages(),
    python_requires = ">=3.11",
    install_requires = [
        "torch>=2.2",
        "transformers>=4.45",
        "accelerate>=0.30",
        "numpy>=1.26",
    ],
)