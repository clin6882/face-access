"""一键运行全部 6 组对比/消融实验、统一测试集评测及门禁演示库初始化。

用法：
  python scripts/run_all_experiments.py [--force] [--epochs N]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

CONFIGS = [
    "configs/m2_small_cnn_softmax.yaml",
    "configs/m3_shufflenet_arcface.yaml",
    "configs/m4_resnet18_softmax.yaml",
    "configs/m5_resnet18_arcface.yaml",
    "configs/m6_resnet18_arcface_noaug.yaml",
]


def run_cmd(cmd: list[str]):
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="强制重新训练已存在权重的模型")
    ap.add_argument("--epochs", type=int, default=0, help="覆盖 YAML 配置中的训练轮数")
    args = ap.parse_args()

    run_cmd([PY, "scripts/download_and_prepare.py"])

    # M1: 传统机器学习 PCA + LDA
    m1_sum = os.path.join(ROOT, "checkpoints", "m1_pca_lda", "summary.json")
    if args.force or not os.path.exists(m1_sum):
        run_cmd([PY, "-m", "src.pca_lda", "--name", "m1_pca_lda"])
    else:
        print("[skip] m1_pca_lda 已训练完成", flush=True)

    # M2 ~ M6: 深度学习对比实验与消融实验
    for cfg_rel in CONFIGS:
        name = os.path.splitext(os.path.basename(cfg_rel))[0]
        sum_p = os.path.join(ROOT, "checkpoints", name, "summary.json")
        if not args.force and os.path.exists(sum_p):
            print(f"[skip] {name} 已训练完成", flush=True)
            continue
        cmd = [PY, "-m", "src.train", "--config", cfg_rel]
        if args.epochs:
            cmd += ["--epochs", str(args.epochs)]
        run_cmd(cmd)

    # 统一评估与图表生成
    run_cmd([PY, "-m", "src.evaluate"])

    # 初始化前端演示门禁数据库
    run_cmd([PY, "scripts/seed_demo.py"])
    print("\n=== 全部训练、评测与门禁演示库构建已完成！运行 `streamlit run app.py` 启动系统 ===", flush=True)


if __name__ == "__main__":
    main()
