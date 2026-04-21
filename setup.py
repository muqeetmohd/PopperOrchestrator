from setuptools import setup, find_packages

setup(
    name="popper-rl",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.0",
        "matplotlib>=3.4.0",
        "scipy>=1.7.0",
    ],
    python_requires=">=3.8",
    description="RL-driven orchestrator for AI validation agents (Popper framework)",
    author="",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
