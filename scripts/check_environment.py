# -*- coding: utf-8 -*-
"""环境检查脚本（阶段一）。

检查 Python、PyTorch、CUDA、Git 版本与可用性，
为后续实验记录环境基线。
"""
import platform
import subprocess
import sys

import torch

# Windows 终端默认 GBK，强制 UTF-8 输出避免中文乱码
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    print("=" * 60)
    print("环境检查报告")
    print("=" * 60)

    # 1. Python 版本
    print(f"[Python] {platform.python_version()} ({sys.executable})")

    # 2. PyTorch 与 CUDA
    print(f"[PyTorch] {torch.__version__}")
    print(f"[CUDA available] {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[GPU] {torch.cuda.get_device_name(0)}")
    else:
        print("[GPU] 无可用 NVIDIA GPU，将使用 CPU 推理（速度较慢，需在实验报告中说明）")

    # 3. Git 版本
    try:
        out = subprocess.run(["git", "--version"], capture_output=True, text=True, check=True)
        print(f"[Git] {out.stdout.strip()}")
    except Exception as e:
        print(f"[Git] 不可用: {e}")

    # 4. 关键第三方库
    for pkg in ["numpy", "timm", "safetensors", "yaml", "matplotlib"]:
        try:
            mod = __import__(pkg)
            print(f"[{pkg}] {getattr(mod, '__version__', 'unknown')}")
        except ImportError:
            print(f"[{pkg}] 未安装")

    print("=" * 60)


if __name__ == "__main__":
    main()
