"""统一模型加载、特征提取与人脸框可视化。"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from src.align import Face, FaceAligner
from src.models import build_backbone, preprocess
from src.pca_lda import EigenFisherModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(ROOT, "checkpoints")

MODEL_LABELS = {
    "m1_pca_lda": "M1: PCA(Eigenfaces) + LDA 子空间 (传统机器学习)",
    "m2_small_cnn_softmax": "M2: SmallCNN (从零训练) + Softmax",
    "m3_shufflenet_arcface": "M3: ShuffleNetV2 (轻量微调) + ArcFace",
    "m4_resnet18_softmax": "M4: ResNet-18 (预训练微调) + Softmax",
    "m5_resnet18_arcface": "M5: ResNet-18 (预训练微调) + ArcFace [推荐]",
    "m6_resnet18_arcface_noaug": "M6: ResNet-18 + ArcFace (无数据增强消融)",
}


@dataclass
class LoadedModel:
    name: str
    title: str
    kind: str  # "sklearn" | "torch"
    model: object
    emb_dim: int
    default_threshold: float
    summary: dict

    def embed_batch(
        self, aligned_faces: np.ndarray, flip_tta: bool = True, batch_size: int = 256
    ) -> np.ndarray:
        """输入 (N, 112, 112, 3) uint8 RGB，返回 (N, D) L2 归一化 float32 特征。"""
        if len(aligned_faces) == 0:
            return np.zeros((0, self.emb_dim), dtype=np.float32)
        if self.kind == "sklearn":
            return self.model.embed(aligned_faces, flip_tta=flip_tta)
        outs = []
        with torch.no_grad():
            for i in range(0, len(aligned_faces), batch_size):
                x = preprocess(torch.from_numpy(aligned_faces[i : i + batch_size]))
                e = self.model(x)
                if flip_tta:
                    e = e + self.model(x.flip(3))
                outs.append(F.normalize(e, dim=1).cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    def embed_one(self, aligned_rgb: np.ndarray, flip_tta: bool = True) -> np.ndarray:
        return self.embed_batch(aligned_rgb[None, ...], flip_tta=flip_tta)[0]


def list_available_models() -> list[str]:
    if not os.path.isdir(CKPT_DIR):
        return []
    found = []
    order = list(MODEL_LABELS.keys())
    for name in sorted(os.listdir(CKPT_DIR)):
        d = os.path.join(CKPT_DIR, name)
        if os.path.exists(os.path.join(d, "best.pt")) or os.path.exists(os.path.join(d, "model.pkl")):
            found.append(name)
    found.sort(key=lambda k: order.index(k) if k in order else 999)
    return found


def load_model(name: str) -> LoadedModel:
    d = os.path.join(CKPT_DIR, name)
    sum_path = os.path.join(d, "summary.json")
    summary = {}
    if os.path.exists(sum_path):
        with open(sum_path, encoding="utf-8") as fp:
            summary = json.load(fp)

    # 读取评估生成的推荐门禁阈值，若尚未生成则使用稳健默认值
    rec_thr = summary.get("recommended_threshold")
    pkl_path = os.path.join(d, "model.pkl")
    pt_path = os.path.join(d, "best.pt")

    if os.path.exists(pkl_path):
        m = EigenFisherModel.load(pkl_path)
        return LoadedModel(
            name=name,
            title=MODEL_LABELS.get(name, name),
            kind="sklearn",
            model=m,
            emb_dim=m.n_lda,
            default_threshold=float(rec_thr if rec_thr is not None else 0.35),
            summary=summary,
        )

    if os.path.exists(pt_path):
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        backbone = build_backbone(cfg["backbone"], int(cfg.get("emb_dim", 512)))
        backbone.load_state_dict(ckpt["backbone"])
        backbone.eval()
        fallback_thr = 0.42 if cfg.get("head") == "arcface" else 0.55
        return LoadedModel(
            name=name,
            title=MODEL_LABELS.get(name, cfg.get("title", name)),
            kind="torch",
            model=backbone,
            emb_dim=int(cfg.get("emb_dim", 512)),
            default_threshold=float(rec_thr if rec_thr is not None else fallback_thr),
            summary=summary,
        )

    raise FileNotFoundError(f"未找到模型权重: {d}")


def _get_cn_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_annotated_image(
    rgb: np.ndarray,
    faces: list[Face],
    decisions: list[dict] | None = None,
) -> np.ndarray:
    """在原图上绘制检测框、五点关键点及中文门禁识别标签。"""
    vis = rgb.copy()
    h, w = vis.shape[:2]
    scale = max(1.0, max(h, w) / 600.0)
    thickness = max(2, int(2 * scale))
    radius = max(2, int(3 * scale))

    for idx, f in enumerate(faces):
        x, y, bw, bh = f.box
        allowed = decisions[idx]["allowed"] if (decisions and idx < len(decisions)) else True
        color = (34, 197, 94) if allowed else (239, 68, 68)
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), color, thickness)
        for lx, ly in f.landmarks:
            cv2.circle(vis, (int(lx), int(ly)), radius, (56, 189, 248), -1)

    if decisions:
        pil_img = Image.fromarray(vis)
        draw = ImageDraw.Draw(pil_img)
        font = _get_cn_font(max(15, int(16 * scale)))
        for idx, f in enumerate(faces):
            if idx >= len(decisions):
                break
            dec = decisions[idx]
            x, y, bw, _ = f.box
            color = (22, 163, 74) if dec["allowed"] else (220, 38, 38)
            tag = dec["label_text"]
            bbox = draw.textbbox((0, 0), tag, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            ty = max(0, y - th - 10)
            draw.rectangle([x, ty, x + tw + 12, ty + th + 8], fill=color)
            draw.text((x + 6, ty + 3), tag, fill=(255, 255, 255), font=font)
        vis = np.array(pil_img)

    return vis


def timed_detect_and_embed(
    aligner: FaceAligner,
    loaded: LoadedModel,
    rgb: np.ndarray,
    max_faces: int = 5,
) -> tuple[list[Face], np.ndarray, dict[str, float]]:
    t0 = time.perf_counter()
    faces = aligner.faces(rgb, max_faces=max_faces)
    t1 = time.perf_counter()
    if not faces:
        return [], np.zeros((0, loaded.emb_dim), dtype=np.float32), {
            "detect_ms": (t1 - t0) * 1000.0,
            "embed_ms": 0.0,
        }
    aligned = np.stack([f.aligned for f in faces], axis=0)
    embs = loaded.embed_batch(aligned, flip_tta=True)
    t2 = time.perf_counter()
    return faces, embs, {
        "detect_ms": (t1 - t0) * 1000.0,
        "embed_ms": (t2 - t1) * 1000.0,
    }
