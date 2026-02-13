#!/usr/bin/env python3
"""
Setup script for Smart Home PPO package
"""

from setuptools import setup, find_packages
import os

# Read version from VERSION file
def get_version():
    with open('VERSION', 'r') as f:
        return f.read().strip()

# Read long description from README
def get_long_description():
    with open('README.md', 'r', encoding='utf-8') as f:
        return f.read()

# Read requirements from requirements.txt
def get_requirements():
    with open('requirements.txt', 'r') as f:
        return [line.strip() for line in f if line.strip() and not line.startswith('#')]

setup(
    name="smart-home-ppo",
    version=get_version(),
    author="Smart Home PPO Team",
    author_email="contact@smarthomeppo.com",
    description="Reinforcement Learning for Smart Home Water Heater Optimization using PPO",
    long_description=get_long_description(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/smart-home-ppo",
    project_urls={
        "Bug Tracker": "https://github.com/yourusername/smart-home-ppo/issues",
        "Documentation": "https://github.com/yourusername/smart-home-ppo#readme",
        "Source Code": "https://github.com/yourusername/smart-home-ppo",
        "Changelog": "https://github.com/yourusername/smart-home-ppo/blob/main/CHANGELOG.md",
    },
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Home Automation",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.9",
    install_requires=get_requirements(),
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "black>=22.0",
            "flake8>=5.0",
            "pre-commit>=2.20",
        ],
        "docs": [
            "sphinx>=5.0",
            "sphinx-rtd-theme>=1.0",
            "myst-parser>=0.18",
        ],
        "gpu": [
            "torch[cuda]>=2.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "smart-home-train=training.train_100_iterations:main",
            "smart-home-test=working_ppo_test:main",
            "smart-home-eval=evaluate_latest_model:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.yml", "*.json", "*.md", "*.txt"],
    },
    keywords=[
        "reinforcement-learning",
        "ppo",
        "smart-home",
        "energy-optimization",
        "water-heater",
        "pytorch",
        "stable-baselines3",
        "cuda",
        "machine-learning",
        "ai",
    ],
    zip_safe=False,
)