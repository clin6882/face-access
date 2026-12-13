"""深度学习人脸识别模型统一训练入口。

用法：
  python -m src.train --config configs/m5_resnet18_arcface.yaml

每个 epoch 结束后在验证集（独立身份，不参与训练）6000 对正负样本上评估 1:1 验证指标，
按验证集 ROC-AUC 保存最优模型权重 best.pt。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.metrics import cosine_scores, make_pairs, verification_metrics
from src.models import build_backbone, build_head, preprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "processed")

DEFAULTS = dict(
    backbone="resnet18",
    head="arcface",
    emb_dim=512,
    epochs=10,
    batch_size=128,
    optimizer="adamw",
    lr=1e-3,
    backbone_lr_mult=0.4,
    momentum=0.9,
    weight_decay=1e-2,
    warmup_epochs=1,
    aug=True,
    s=30.0,
    m=0.40,
    margin_warmup_epochs=2,
    seed=42,
    threads=16,
    val_pairs=3000,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def augment(x: torch.Tensor) -> torch.Tensor:
    """x: (N, 3, H, W) in [-1, 1]。随机水平翻转 + 亮度/对比度扰动 + 小幅平移裁剪。"""
    n = x.size(0)
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    b = (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.35
    c = 1.0 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.35
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * c + mean + b).clamp(-1.0, 1.0)
    pad = 5
    xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    dx = int(torch.randint(0, 2 * pad + 1, (1,)).item())
    dy = int(torch.randint(0, 2 * pad + 1, (1,)).item())
    return xp[:, :, dy : dy + x.size(2), dx : dx + x.size(3)]


@torch.no_grad()
def embed(backbone: torch.nn.Module, faces: np.ndarray, batch: int = 256, flip_tta: bool = True) -> np.ndarray:
    backbone.eval()
    out = []
    for i in range(0, len(faces), batch):
        x = preprocess(torch.from_numpy(faces[i : i + batch]))
        e = backbone(x)
        if flip_tta:
            e = e + backbone(x.flip(3))
        out.append(F.normalize(e, dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


def lr_factor(step: int, total: int, warmup: int) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


def build_optimizer(backbone: torch.nn.Module, head: torch.nn.Module, cfg: dict):
    base_lr = float(cfg["lr"])
    mult = float(cfg.get("backbone_lr_mult", 1.0))
    wd = float(cfg["weight_decay"])

    groups = []
    for base_mult, mod in [(mult, backbone.body), (1.0, backbone.head), (1.0, head)]:
        decay, no_decay = [], []
        for p in mod.parameters():
            if not p.requires_grad:
                continue
            (decay if p.ndim > 1 else no_decay).append(p)
        if decay:
            groups.append({"params": decay, "weight_decay": wd, "base_lr": base_lr * base_mult})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0, "base_lr": base_lr * base_mult})

    if cfg.get("optimizer", "adamw").lower() == "adamw":
        return torch.optim.AdamW(groups, lr=base_lr)
    return torch.optim.SGD(groups, lr=base_lr, momentum=float(cfg["momentum"]), nesterov=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=0)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as fp:
        cfg = {**DEFAULTS, **yaml.safe_load(fp)}
    if args.epochs:
        cfg["epochs"] = args.epochs

    name = cfg["name"]
    out_dir = os.path.join(ROOT, "checkpoints", name)
    os.makedirs(out_dir, exist_ok=True)
    set_seed(int(cfg["seed"]))
    if cfg.get("threads"):
        torch.set_num_threads(int(cfg["threads"]))

    X = np.load(os.path.join(DATA, "train_faces.npy"))
    y = np.load(os.path.join(DATA, "train_labels.npy"))
    Xv = np.load(os.path.join(DATA, "val_faces.npy"))
    yv = np.load(os.path.join(DATA, "val_labels.npy"))
    vpairs = make_pairs(yv, int(cfg["val_pairs"]), int(cfg["val_pairs"]), seed=0)
    n_cls = int(y.max()) + 1

    backbone = build_backbone(cfg["backbone"], int(cfg["emb_dim"]))
    head = build_head(cfg["head"], int(cfg["emb_dim"]), n_cls, s=float(cfg["s"]), m=float(cfg["m"]))
    n_params = sum(p.numel() for p in backbone.parameters())
    print(
        f"[{name}] 骨干={cfg['backbone']} ({n_params / 1e6:.2f}M 参数) 头={cfg['head']} aug={cfg['aug']} | "
        f"训练 {len(X)} 张/{n_cls} 人, 验证 {len(Xv)} 张/{len(vpairs)} 对",
        flush=True,
    )

    opt = build_optimizer(backbone, head, cfg)
    bs = int(cfg["batch_size"])
    steps_per_epoch = len(X) // bs
    total_steps = int(cfg["epochs"]) * steps_per_epoch
    warmup_steps = int(cfg["warmup_epochs"]) * steps_per_epoch
    m_warm_steps = int(cfg["margin_warmup_epochs"]) * steps_per_epoch

    log_path = os.path.join(out_dir, "train_log.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as fp:
        csv.writer(fp).writerow(
            [
                "epoch",
                "train_loss",
                "train_acc",
                "val_auc",
                "val_acc",
                "val_eer",
                "val_tar@far=0.01",
                "lr",
                "epoch_time_s",
            ]
        )

    best_auc, best_val, step, t_start = -1.0, {}, 0, time.time()
    for ep in range(int(cfg["epochs"])):
        backbone.train()
        head.train()
        perm = np.random.permutation(len(X))
        t0, loss_sum, acc_sum, nb = time.time(), 0.0, 0.0, 0
        cur_lr = float(cfg["lr"])
        for b in range(steps_per_epoch):
            idx = perm[b * bs : (b + 1) * bs]
            xb = preprocess(torch.from_numpy(X[idx]))
            if cfg["aug"]:
                xb = augment(xb)
            yb = torch.from_numpy(y[idx]).long()

            fac = lr_factor(step, total_steps, warmup_steps)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * fac
            cur_lr = float(cfg["lr"]) * fac

            if hasattr(head, "cur_m"):
                if m_warm_steps > 0:
                    head.cur_m = float(cfg["m"]) * min(1.0, step / max(1, m_warm_steps))
                else:
                    head.cur_m = float(cfg["m"])

            emb_b = backbone(xb)
            logits = head(emb_b, yb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) + list(head.parameters()), 5.0)
            opt.step()

            loss_sum += float(loss.item())
            acc_sum += float((logits.argmax(1) == yb).float().mean().item())
            nb += 1
            step += 1
            if b % 40 == 0 or b == steps_per_epoch - 1:
                el = max(time.time() - t0, 1e-3)
                print(
                    f"  ep{ep + 1:02d} {b + 1:3d}/{steps_per_epoch} loss={loss_sum / nb:.3f} "
                    f"acc={acc_sum / nb:.3f} lr={cur_lr:.5f} ({nb * bs / el:.0f} img/s)",
                    flush=True,
                )
            if args.max_steps and step >= args.max_steps:
                break

        ep_time = time.time() - t0
        emb_v = embed(backbone, Xv)
        met, _ = verification_metrics(cosine_scores(emb_v, vpairs), vpairs[:, 2])
        print(
            f"[{name}] Epoch {ep + 1}/{cfg['epochs']} | loss={loss_sum / nb:.3f} "
            f"val_auc={met['auc']:.4f} val_acc={met['best_acc']:.4f} "
            f"val_eer={met['eer']:.4f} tar@1%={met['tar@far=0.01']:.4f} ({ep_time:.1f}s)",
            flush=True,
        )
        with open(log_path, "a", newline="", encoding="utf-8") as fp:
            csv.writer(fp).writerow(
                [
                    ep + 1,
                    round(loss_sum / nb, 5),
                    round(acc_sum / nb, 5),
                    round(met["auc"], 5),
                    round(met["best_acc"], 5),
                    round(met["eer"], 5),
                    round(met["tar@far=0.01"], 5),
                    round(cur_lr, 7),
                    round(ep_time, 2),
                ]
            )
        state = {
            "config": cfg,
            "backbone": backbone.state_dict(),
            "epoch": ep + 1,
            "val": met,
            "n_params": n_params,
        }
        torch.save(state, os.path.join(out_dir, "last.pt"))
        if met["auc"] > best_auc:
            best_auc = met["auc"]
            best_val = met
            torch.save(state, os.path.join(out_dir, "best.pt"))
        if args.max_steps and step >= args.max_steps:
            break

    summary = {
        "config": cfg,
        "n_params": n_params,
        "best_val_auc": best_auc,
        "val_metrics": best_val,
        "train_minutes": (time.time() - t_start) / 60.0,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    print(
        f"[{name}] 训练完成 | 最佳 val_auc={best_auc:.4f} | 总耗时 {(time.time() - t_start) / 60:.1f} 分钟",
        flush=True,
    )


if __name__ == "__main__":
    main()
