import os
from pathlib import Path

import setuptools

# Change directory to allow installation from anywhere
script_folder = Path(__file__).resolve().parent
os.chdir(script_folder)

requirements = []
for raw_line in (script_folder / "requirements.txt").read_text(encoding="utf-8").splitlines():
    line = raw_line.split("#", 1)[0].strip()
    if line:
        requirements.append(line)

setuptools.setup(
    name="navsim",
    version="1.1.0",
    author="University of Tuebingen",
    author_email="kashyap.chitta@uni-tuebingen.de",
    description="NAVSIM: Data-Driven Non-Reactive Autonomous Vehicle Simulation and Benchmarking",
    url="https://github.com/autonomousvision/navsim",
    python_requires=">=3.9",
    packages=setuptools.find_packages(include=["navsim", "navsim.*"]),
    package_dir={"": "."},
    package_data={"navsim": ["planning/script/config/**/*.yaml"]},
    include_package_data=True,
    classifiers=[
        "Programming Language :: Python :: 3.9",
        "Operating System :: OS Independent",
        "License :: Free for non-commercial use",
    ],
    license="apache-2.0",
    install_requires=requirements,
)
