"""人脸检测 + 五点对齐。

检测器：OpenCV 自带的 YuNet（轻量 CNN 检测器，输出人脸框 + 5 个关键点）。
对齐：用相似变换把 5 个关键点对齐到 ArcFace 标准模板，输出 112x112 的 RGB 人脸。
训练数据预处理和前端推理都调用这里，保证两边预处理完全一致。
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YUNET_PATH = os.path.join(ROOT, "weights", "face_detection_yunet_2023mar.onnx")

# ArcFace / InsightFace 112x112 标准模板：左眼、右眼、鼻尖、左嘴角、右嘴角（图像坐标）
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
FACE_SIZE = 112


@dataclass
class Face:
    box: tuple          # (x, y, w, h)，原图坐标
    landmarks: np.ndarray  # (5, 2)
    score: float
    aligned: np.ndarray    # (112, 112, 3) RGB uint8


class FaceAligner:
    def __init__(self, score_threshold: float = 0.6, nms_threshold: float = 0.3, top_k: int = 50):
        if not os.path.exists(YUNET_PATH):
            raise FileNotFoundError(f"缺少检测模型 {YUNET_PATH}，请先运行 scripts/download_data.ps1")
        self.det = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), score_threshold, nms_threshold, top_k)

    def detect(self, rgb: np.ndarray) -> np.ndarray:
        """返回 (N, 15) 的数组：x, y, w, h, 5 个关键点 (x, y), score。"""
        h, w = rgb.shape[:2]
        # 太大的图先缩小再检测，速度更快
        scale = 1.0
        if max(h, w) > 640:
            scale = 640.0 / max(h, w)
            rgb_small = cv2.resize(rgb, (int(w * scale), int(h * scale)))
        else:
            rgb_small = rgb
        bgr = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2BGR)
        self.det.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = self.det.detect(bgr)
        if faces is None:
            return np.zeros((0, 15), dtype=np.float32)
        faces = faces.astype(np.float32)
        faces[:, :14] /= scale
        return faces

    @staticmethod
    def align(rgb: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        lm = np.asarray(landmarks, dtype=np.float32).reshape(5, 2).copy()
        # YuNet 的顺序是“本人右眼、本人左眼、鼻尖、本人右嘴角、本人左嘴角”，
        # 本人右眼在图像左侧，与模板的图像坐标顺序一致；这里再按 x 坐标兜底排序一次。
        if lm[0, 0] > lm[1, 0]:
            lm[[0, 1]] = lm[[1, 0]]
        if lm[3, 0] > lm[4, 0]:
            lm[[3, 4]] = lm[[4, 3]]
        M, _ = cv2.estimateAffinePartial2D(lm, ARCFACE_TEMPLATE, method=cv2.LMEDS)
        if M is None:
            raise ValueError("无法估计对齐变换")
        return cv2.warpAffine(rgb, M, (FACE_SIZE, FACE_SIZE), borderValue=0.0)

    def faces(self, rgb: np.ndarray, max_faces: int | None = None) -> list[Face]:
        """检测并对齐图中所有人脸，按面积从大到小排列。"""
        dets = self.detect(rgb)
        order = np.argsort(-(dets[:, 2] * dets[:, 3])) if len(dets) else []
        out = []
        for i in order[: max_faces or len(order)]:
            d = dets[i]
            lm = d[4:14].reshape(5, 2)
            out.append(Face(box=tuple(int(v) for v in d[:4]), landmarks=lm,
                            score=float(d[14]), aligned=self.align(rgb, lm)))
        return out

    def central_face(self, rgb: np.ndarray) -> np.ndarray | None:
        """数据集预处理用：取离图像中心最近的那张脸（LFW / CelebA 中目标人物都在中心）。"""
        dets = self.detect(rgb)
        if len(dets) == 0:
            return None
        h, w = rgb.shape[:2]
        cx = dets[:, 0] + dets[:, 2] / 2
        cy = dets[:, 1] + dets[:, 3] / 2
        dist = (cx - w / 2) ** 2 + (cy - h / 2) ** 2
        d = dets[int(np.argmin(dist))]
        try:
            return self.align(rgb, d[4:14])
        except ValueError:
            return None


def read_rgb(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)  # 兼容中文路径
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"无法读取图片 {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
