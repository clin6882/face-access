"""传统机器学习基线（M1）：Eigenfaces (PCA) + Fisherfaces (LDA) 子空间特征提取。

流程：
1. 将 112x112 RGB 对齐人脸转为 64x64 灰度图，并做单图零均值单位方差标准化（减弱整体光照差异）。
2. PCA 降维（保留前 n_pca 个主成分，即“特征脸” Eigenfaces），去除高维像素噪声并避免类内散布矩阵奇异。
3. LDA（线性判别分析）在 PCA 子空间上最大化类间散度与类内散度之比，得到 n_lda 维判别特征并做 L2 归一化。
4. 推理阶段与深度模型完全一致：提取 L2 归一化特征向量，使用余弦相似度完成 1:1 验证与 1:N 门禁比对。
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src.metrics import cosine_scores, make_pairs, verification_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "processed")


def faces_to_flat_gray(faces: np.ndarray, size: int = 64) -> np.ndarray:
    """(N, 112, 112, 3) uint8 -> (N, size*size) float32，逐图归一化。"""
    out = np.empty((len(faces), size * size), dtype=np.float32)
    for i, img in enumerate(faces):
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        if g.shape[0] != size:
            g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
        v = g.astype(np.float32).reshape(-1)
        v = (v - v.mean()) / (v.std() + 1e-5)
        out[i] = v
    return out


class EigenFisherModel:
    def __init__(self, img_size: int = 64, n_pca: int = 256, n_lda: int = 128, seed: int = 42):
        self.img_size = img_size
        self.n_pca = n_pca
        self.n_lda = n_lda
        self.pca = PCA(n_components=n_pca, whiten=True, svd_solver="randomized", random_state=seed)
        self.lda = LinearDiscriminantAnalysis(n_components=n_lda)

    def fit(self, faces: np.ndarray, labels: np.ndarray) -> "EigenFisherModel":
        X = faces_to_flat_gray(faces, self.img_size)
        Z = self.pca.fit_transform(X)
        max_lda = min(self.n_lda, len(np.unique(labels)) - 1, Z.shape[1])
        self.n_lda = max_lda
        self.lda = LinearDiscriminantAnalysis(n_components=max_lda)
        self.lda.fit(Z, labels)
        return self

    def embed(self, faces: np.ndarray, flip_tta: bool = True) -> np.ndarray:
        X = faces_to_flat_gray(faces, self.img_size)
        e = self.lda.transform(self.pca.transform(X)).astype(np.float32)
        if flip_tta:
            Xf = faces_to_flat_gray(faces[:, :, ::-1, :], self.img_size)
            ef = self.lda.transform(self.pca.transform(Xf)).astype(np.float32)
            e = e + ef
        norm = np.linalg.norm(e, axis=1, keepdims=True) + 1e-8
        return e / norm

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "img_size": self.img_size,
            "n_pca": self.n_pca,
            "n_lda": self.n_lda,
            "pca": self.pca,
            "lda": self.lda,
        }
        with open(path, "wb") as fp:
            pickle.dump(payload, fp)

    @staticmethod
    def load(path: str) -> "EigenFisherModel":
        with open(path, "rb") as fp:
            payload = pickle.load(fp)
        obj = EigenFisherModel(
            img_size=payload["img_size"],
            n_pca=payload["n_pca"],
            n_lda=payload["n_lda"],
        )
        obj.pca = payload["pca"]
        obj.lda = payload["lda"]
        return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="m1_pca_lda")
    ap.add_argument("--n-pca", type=int, default=256)
    ap.add_argument("--n-lda", type=int, default=128)
    ap.add_argument("--img-size", type=int, default=64)
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, "checkpoints", args.name)
    os.makedirs(out_dir, exist_ok=True)

    X = np.load(os.path.join(DATA, "train_faces.npy"))
    y = np.load(os.path.join(DATA, "train_labels.npy"))
    Xv = np.load(os.path.join(DATA, "val_faces.npy"))
    yv = np.load(os.path.join(DATA, "val_labels.npy"))

    t0 = time.time()
    model = EigenFisherModel(img_size=args.img_size, n_pca=args.n_pca, n_lda=args.n_lda)
    model.fit(X, y)
    fit_sec = time.time() - t0

    vpairs = make_pairs(yv, 3000, 3000, seed=0)
    emb_v = model.embed(Xv)
    met, _ = verification_metrics(cosine_scores(emb_v, vpairs), vpairs[:, 2])

    model.save(os.path.join(out_dir, "model.pkl"))
    summary = {
        "config": {
            "name": args.name,
            "backbone": "pca_lda",
            "head": "lda_cosine",
            "emb_dim": model.n_lda,
            "n_pca": args.n_pca,
            "img_size": args.img_size,
            "explained_variance_ratio_sum": float(np.sum(model.pca.explained_variance_ratio_)),
        },
        "best_val_auc": met["auc"],
        "val_metrics": met,
        "train_minutes": fit_sec / 60.0,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    print(
        f"[{args.name}] 训练完成 ({fit_sec:.1f}s) | PCA 累计方差解释率="
        f"{summary['config']['explained_variance_ratio_sum']:.3f} | "
        f"val_auc={met['auc']:.4f} val_acc={met['best_acc']:.4f} eer={met['eer']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
