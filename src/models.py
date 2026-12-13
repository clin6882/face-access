"""人脸特征提取骨干网络与分类/度量学习损失头。

训练阶段：骨干网络提取 512 维特征 -> 分类头（Softmax 或 ArcFace）-> 交叉熵损失。
推理阶段：移除分类头，提取 L2 归一化后的特征向量，通过余弦相似度完成验证与门禁检索。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class SmallCNN(nn.Module):
    """从零训练的轻量 4 阶段卷积网络（自定义基线 M2）。"""

    def __init__(self, emb_dim: int = 512, widths=(32, 64, 128, 256)):
        super().__init__()
        layers, c_in = [], 3
        for c in widths:
            layers += [
                nn.Conv2d(c_in, c, 3, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
                nn.Conv2d(c, c, 3, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            c_in = c
        self.body = nn.Sequential(*layers)  # 112 -> 7
        self.head = nn.Sequential(
            nn.BatchNorm2d(c_in),
            nn.Dropout(0.2),
            nn.Flatten(),
            nn.Linear(c_in * 7 * 7, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class ShuffleNetFace(nn.Module):
    """ShuffleNetV2-x1.0 轻量化骨干网络（移动端高速门禁方案 M3）。"""

    def __init__(self, emb_dim: int = 512, pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None
        s = torchvision.models.shufflenet_v2_x1_0(weights=weights)
        self.body = nn.Sequential(s.conv1, s.maxpool, s.stage2, s.stage3, s.stage4, s.conv5)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.BatchNorm2d(1024),
            nn.Dropout(0.2),
            nn.Flatten(),
            nn.Linear(1024 * 4, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class ResNetFace(nn.Module):
    """ResNet-18 骨干网络 + BN-Dropout-FC-BN 空间嵌入头（M4 / M5）。"""

    def __init__(self, emb_dim: int = 512, pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        self.body = nn.Sequential(
            r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4
        )
        # 112x112 输入经 5 次下采样后得到 4x4x512 特征图
        self.head = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.Dropout(0.25),
            nn.Flatten(),
            nn.Linear(512 * 4 * 4, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class SoftmaxHead(nn.Module):
    """标准线性分类头（配合交叉熵损失）。"""

    def __init__(self, emb_dim: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(emb_dim, n_classes)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        return self.fc(emb)


class ArcFaceHead(nn.Module):
    """ArcFace 加性角度间隔损失头（Deng et al., CVPR 2019）。

    将特征与类别中心权重均做 L2 归一化，在真实类别夹角 theta 上施加加性角度间隔 m：
    logit_y = s * cos(theta_y + m)，其余类别为 s * cos(theta_j)。
    """

    def __init__(self, emb_dim: int, n_classes: int, s: float = 30.0, m: float = 0.40):
        super().__init__()
        self.W = nn.Parameter(torch.empty(n_classes, emb_dim))
        nn.init.xavier_uniform_(self.W)
        self.s = s
        self.m = m
        self.cur_m = m

    def forward(self, emb: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        cos = F.linear(F.normalize(emb), F.normalize(self.W)).clamp(-1 + 1e-6, 1 - 1e-6)
        if labels is None:
            return cos * self.s
        m = self.cur_m
        if m <= 1e-6:
            return cos * self.s
        sin = torch.sqrt((1.0 - cos * cos).clamp(min=1e-12))
        cos_m, sin_m = math.cos(m), math.sin(m)
        phi = cos * cos_m - sin * sin_m
        th = math.cos(math.pi - m)
        mm = math.sin(math.pi - m) * m
        phi = torch.where(cos > th, phi, cos - mm)
        onehot = F.one_hot(labels, cos.size(1)).bool()
        return torch.where(onehot, phi, cos) * self.s


def build_backbone(name: str, emb_dim: int = 512) -> nn.Module:
    if name == "small_cnn":
        return SmallCNN(emb_dim)
    if name == "shufflenet_v2":
        return ShuffleNetFace(emb_dim, pretrained=True)
    if name == "resnet18":
        return ResNetFace(emb_dim, pretrained=True)
    if name == "resnet18_scratch":
        return ResNetFace(emb_dim, pretrained=False)
    raise ValueError(f"未知骨干网络: {name}")


def build_head(name: str, emb_dim: int, n_classes: int, **kw) -> nn.Module:
    if name == "softmax":
        return SoftmaxHead(emb_dim, n_classes)
    if name == "arcface":
        return ArcFaceHead(emb_dim, n_classes, s=kw.get("s", 30.0), m=kw.get("m", 0.40))
    raise ValueError(f"未知分类头: {name}")


def preprocess(batch_uint8: torch.Tensor) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (N, 3, H, W) float32，归一化至 [-1, 1]。"""
    x = batch_uint8.permute(0, 3, 1, 2).float()
    return (x - 127.5) / 128.0
