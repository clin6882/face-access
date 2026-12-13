"""兼容入口：调用 download_and_prepare.py 一键准备检测权重、CASIA-WebFace 子集与 LFW 测试集。"""
from scripts.download_and_prepare import main

if __name__ == "__main__":
    main()
