"""统一实验评估与可视化图表生成脚本。

评估内容：
1. LFW 标准 6,000 对 10 折交叉验证（1:1 人脸验证：Accuracy、ROC-AUC、EER、TAR@FAR）。
2. 基于 LFW 的 1:N 模拟宿舍门禁开放集评测（40 名登记住户 + 120 名未登记陌生访客；
   阈值严格在独立的 CASIA 验证集 1:40 开放集分布上标定，避免测试集数据泄漏）。
3. CPU 单张端到端推理耗时分解（YuNet 检测对齐 + 特征提取 + 住户库余弦检索）。
4. 自动生成用于课程报告与前端展示的全套高分辨率中文图表与汇总表（results/）。
"""
from __future__ import annotations

import csv
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_num_threads(16)

from src.align import FaceAligner, read_rgb
from src.inference import MODEL_LABELS, LoadedModel, list_available_models, load_model
from src.metrics import cosine_scores, kfold_accuracy, verification_metrics

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "processed")
RAW_UNCROPPED = os.path.join(ROOT, "data", "raw", "lfw_uncropped")
RESULTS = os.path.join(ROOT, "results")

SHORT_NAMES = {
    "m1_pca_lda": "M1: PCA+LDA",
    "m2_small_cnn_softmax": "M2: SmallCNN+Softmax",
    "m3_shufflenet_arcface": "M3: ShuffleNetV2+ArcFace",
    "m4_resnet18_softmax": "M4: ResNet18+Softmax",
    "m5_resnet18_arcface": "M5: ResNet18+ArcFace",
    "m6_resnet18_arcface_noaug": "M6: ResNet18+ArcFace(无增强)",
}

COLORS = {
    "m1_pca_lda": "#64748b",
    "m2_small_cnn_softmax": "#f59e0b",
    "m3_shufflenet_arcface": "#10b981",
    "m4_resnet18_softmax": "#3b82f6",
    "m5_resnet18_arcface": "#ef4444",
    "m6_resnet18_arcface_noaug": "#8b5cf6",
}


def build_openset_split(
    faces_len_by_id: dict[int | str, list[int]],
    n_enrolled: int = 40,
    n_enroll_shots: int = 3,
    max_gen_probes: int = 7,
    n_strangers: int = 120,
    max_imp_probes: int = 3,
    seed: int = 42,
):
    """构建 1:N 开放集门禁测试划分（登记库、住户正样本探测集、陌生人负样本探测集）。"""
    rng = np.random.default_rng(seed)
    rich = sorted([k for k, v in faces_len_by_id.items() if len(v) >= n_enroll_shots + 3],
                  key=lambda k: (-len(faces_len_by_id[k]), str(k)))
    if len(rich) < n_enrolled:
        rich = sorted([k for k, v in faces_len_by_id.items() if len(v) >= n_enroll_shots + 1],
                      key=lambda k: (-len(faces_len_by_id[k]), str(k)))
    enrolled_ids = list(rich[:n_enrolled])
    enrolled_set = set(enrolled_ids)
    other_ids = [k for k in sorted(faces_len_by_id.keys(), key=str) if k not in enrolled_set]
    rng.shuffle(other_ids)
    stranger_ids = list(other_ids[:n_strangers])

    gallery_idx: list[list[int]] = []
    gen_probes: list[tuple[int, int]] = []  # (img_idx, res_slot 0..n_enrolled-1)
    for slot, pid in enumerate(enrolled_ids):
        imgs = list(faces_len_by_id[pid])
        rng.shuffle(imgs)
        gallery_idx.append(imgs[:n_enroll_shots])
        for q in imgs[n_enroll_shots : n_enroll_shots + max_gen_probes]:
            gen_probes.append((q, slot))

    imp_probes: list[int] = []
    for pid in stranger_ids:
        imgs = list(faces_len_by_id[pid])
        rng.shuffle(imgs)
        imp_probes.extend(imgs[:max_imp_probes])

    return {
        "enrolled_ids": enrolled_ids,
        "gallery_idx": gallery_idx,
        "gen_probes": gen_probes,
        "imp_probes": imp_probes,
    }


def eval_openset_embeddings(embs: np.ndarray, split: dict):
    """给定全量特征矩阵，计算 1:N 原型匹配得分、闭集 Top-1 及全阈值曲线。"""
    protos = []
    for g_idxs in split["gallery_idx"]:
        p = embs[g_idxs].mean(axis=0)
        p = p / (np.linalg.norm(p) + 1e-8)
        protos.append(p)
    P = np.stack(protos, axis=0)  # (N_enrolled, D)

    gen_img_idxs = [q for q, _ in split["gen_probes"]]
    gen_true_slots = np.array([s for _, s in split["gen_probes"]], dtype=np.int64)
    gen_sim_mat = embs[gen_img_idxs] @ P.T
    gen_pred_slots = np.argmax(gen_sim_mat, axis=1)
    gen_max_scores = gen_sim_mat[np.arange(len(gen_img_idxs)), gen_pred_slots]
    closed_top1 = float(np.mean(gen_pred_slots == gen_true_slots))

    imp_sim_mat = embs[split["imp_probes"]] @ P.T
    imp_pred_slots = np.argmax(imp_sim_mat, axis=1)
    imp_max_scores = imp_sim_mat[np.arange(len(split["imp_probes"])), imp_pred_slots]

    thrs = np.linspace(-0.1, 0.95, 1051)
    fars = np.array([np.mean(imp_max_scores >= t) for t in thrs])
    frrs = np.array([np.mean(gen_max_scores < t) for t in thrs])
    k_eer = int(np.argmin(np.abs(fars - frrs)))
    door_eer = float((fars[k_eer] + frrs[k_eer]) / 2.0)
    thr_eer = float(thrs[k_eer])

    # 安全优先门禁阈值：验证集上 FAR <= 5% 的最低阈值（若无则取 EER 阈值）
    ok_sec = np.flatnonzero(fars <= 0.05)
    thr_sec = float(thrs[ok_sec[0]]) if len(ok_sec) else thr_eer

    return {
        "P": P,
        "closed_top1": closed_top1,
        "gen_max_scores": gen_max_scores,
        "gen_pred_slots": gen_pred_slots,
        "gen_true_slots": gen_true_slots,
        "imp_max_scores": imp_max_scores,
        "imp_pred_slots": imp_pred_slots,
        "thrs": thrs,
        "fars": fars,
        "frrs": frrs,
        "door_eer": door_eer,
        "thr_eer": thr_eer,
        "thr_sec": thr_sec,
    }


def calibrate_door_threshold_on_val(
    val_embs: np.ndarray, val_by_id: dict[int, list[int]], n_gallery: int = 40
) -> float:
    """在独立验证集上通过多次随机 1:40 开放集抽样稳健标定门禁阈值（全程不接触 LFW 测试集）。"""
    gen_scores_all, imp_scores_all = [], []
    for sd in range(10):
        sp = build_openset_split(
            val_by_id,
            n_enrolled=min(n_gallery, len(val_by_id) - 15),
            n_strangers=20,
            max_imp_probes=5,
            seed=100 + sd,
        )
        r = eval_openset_embeddings(val_embs, sp)
        gen_scores_all.append(r["gen_max_scores"])
        imp_scores_all.append(r["imp_max_scores"])
    gen_s = np.concatenate(gen_scores_all)
    imp_s = np.concatenate(imp_scores_all)
    thrs = np.linspace(-0.1, 0.95, 1051)
    fars = np.array([np.mean(imp_s >= t) for t in thrs])
    frrs = np.array([np.mean(gen_s < t) for t in thrs])
    # 选取验证集上使 1.5*FAR + FRR 最小（安全略优先于拒识）的平衡门禁工作点
    k = int(np.argmin(1.4 * fars + frrs))
    return float(round(thrs[k], 3))


def metrics_at_threshold(res: dict, thr: float) -> dict:
    gen_scores = res["gen_max_scores"]
    gen_correct_id = res["gen_pred_slots"] == res["gen_true_slots"]
    imp_scores = res["imp_max_scores"]

    far = float(np.mean(imp_scores >= thr))
    frr = float(np.mean(gen_scores < thr))
    # 开放集门禁综合正确率：住户既被放行又匹配到正确身份 + 陌生人被成功拦截
    gen_ok = int(np.sum((gen_scores >= thr) & gen_correct_id))
    imp_ok = int(np.sum(imp_scores < thr))
    overall_acc = (gen_ok + imp_ok) / (len(gen_scores) + len(imp_scores))
    return {
        "threshold": float(thr),
        "far": far,
        "frr": frr,
        "tar": 1.0 - frr,
        "open_overall_acc": float(overall_acc),
    }


def benchmark_latency(models: list[LoadedModel], sample_face: np.ndarray) -> tuple[float, dict[str, float], float]:
    detect_ms = 0.0
    if os.path.isdir(RAW_UNCROPPED):
        files = [os.path.join(RAW_UNCROPPED, f) for f in sorted(os.listdir(RAW_UNCROPPED)) if f.endswith(".jpg")][:25]
        if files:
            aligner = FaceAligner()
            imgs = [read_rgb(p) for p in files]
            aligner.faces(imgs[0])  # warmup
            t0 = time.perf_counter()
            for im in imgs:
                aligner.faces(im)
            detect_ms = (time.perf_counter() - t0) * 1000.0 / len(imgs)

    embed_ms_map: dict[str, float] = {}
    for m in models:
        for _ in range(3):
            m.embed_one(sample_face, flip_tta=True)
        t0 = time.perf_counter()
        n_runs = 40
        for _ in range(n_runs):
            m.embed_one(sample_face, flip_tta=True)
        embed_ms_map[m.name] = (time.perf_counter() - t0) * 1000.0 / n_runs

    fake_gallery = np.random.randn(40, 512).astype(np.float32)
    fake_q = np.random.randn(512).astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(1000):
        _ = int(np.argmax(fake_gallery @ fake_q))
    match_ms = (time.perf_counter() - t0) * 1000.0 / 1000.0
    return detect_ms, embed_ms_map, match_ms


def plot_training_curves(model_names: list[str]):
    logs = {}
    for name in model_names:
        p = os.path.join(ROOT, "checkpoints", name, "train_log.csv")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fp:
                rows = list(csv.DictReader(fp))
            if rows:
                logs[name] = rows
    if not logs:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200)
    for name, rows in logs.items():
        eps = [int(r["epoch"]) for r in rows]
        losses = [float(r["train_loss"]) for r in rows]
        aucs = [float(r["val_auc"]) * 100 for r in rows]
        lbl = SHORT_NAMES.get(name, name)
        col = COLORS.get(name, None)
        ax1.plot(eps, losses, marker="o", markersize=4, linewidth=2, label=lbl, color=col)
        ax2.plot(eps, aucs, marker="s", markersize=4, linewidth=2, label=lbl, color=col)

    ax1.set_title("训练损失收敛曲线 (Training Loss)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("训练轮次 (Epoch)")
    ax1.set_ylabel("交叉熵损失 (Cross-Entropy Loss)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5)

    ax2.set_title("独立验证集 1:1 验证 ROC-AUC 变化", fontsize=12, fontweight="bold")
    ax2.set_xlabel("训练轮次 (Epoch)")
    ax2.set_ylabel("验证集 ROC-AUC (%)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "training_curves.png"), bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]]):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)
    for name, (fpr, tpr, auc_val) in roc_data.items():
        lbl = f"{SHORT_NAMES.get(name, name)} (AUC={auc_val:.4f})"
        col = COLORS.get(name, None)
        lw = 2.5 if name == "m5_resnet18_arcface" else 1.8
        ax1.plot(fpr * 100, tpr * 100, linewidth=lw, label=lbl, color=col)
        mask = fpr > 1e-4
        ax2.semilogx(fpr[mask] * 100, tpr[mask] * 100, linewidth=lw, label=lbl, color=col)

    ax1.plot([0, 100], [0, 100], "k--", alpha=0.35, linewidth=1)
    ax1.set_title("LFW 6000对标准测试集 ROC 曲线（线性坐标）", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("误识率 FAR (%)")
    ax1.set_ylabel("通过率 TAR (%)")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(40, 101)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8, loc="lower right")

    ax2.set_title("低误识区间 ROC 放大对比（对数横轴）", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("误识率 FAR (%, 对数刻度)")
    ax2.set_ylabel("通过率 TAR (%)")
    ax2.set_xlim(0.05, 100)
    ax2.set_ylim(10, 101)
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "roc_comparison.png"), bbox_inches="tight")
    plt.close(fig)


def plot_far_frr_and_dist(door_results: dict[str, dict], main_name: str, cal_thr: float):
    r_main = door_results[main_name]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=200)

    thrs = r_main["thrs"]
    ax1.plot(thrs, r_main["fars"] * 100, color="#ef4444", linewidth=2.3, label="误识率 FAR（陌生人被放行）")
    ax1.plot(thrs, r_main["frrs"] * 100, color="#2563eb", linewidth=2.3, label="拒识率 FRR（住户被拒之门外）")
    ax1.axvline(cal_thr, color="#16a34a", linestyle="--", linewidth=1.8, label=f"选定门禁阈值 τ={cal_thr:.2f}")
    ax1.scatter([r_main["thr_eer"]], [r_main["door_eer"] * 100], color="#7c3aed", zorder=5,
                label=f"等错误率点 EER={r_main['door_eer'] * 100:.1f}%")
    ax1.set_title(f"门禁阈值权衡曲线 ({SHORT_NAMES.get(main_name, main_name)})", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("余弦相似度阈值 τ")
    ax1.set_ylabel("错误率 (%)")
    ax1.set_xlim(0.0, 0.85)
    ax1.set_ylim(0, 100)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5)

    bins = np.linspace(-0.05, 0.90, 42)
    ax2.hist(r_main["imp_max_scores"], bins=bins, density=True, alpha=0.58, color="#ef4444",
             label="未登记陌生访客（负样本最大相似度）", edgecolor="white")
    ax2.hist(r_main["gen_max_scores"], bins=bins, density=True, alpha=0.58, color="#22c55e",
             label="已登记宿舍住户（正样本最大相似度）", edgecolor="white")
    ax2.axvline(cal_thr, color="#15803d", linestyle="--", linewidth=2.0, label=f"门禁判决阈值 τ={cal_thr:.2f}")
    ax2.set_title("1:40 开放集门禁最大余弦相似度分布", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("与住户特征库的最大余弦相似度")
    ax2.set_ylabel("概率密度")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "far_frr_threshold.png"), bbox_inches="tight")
    plt.close(fig)


def plot_model_bars(summary_rows: list[dict]):
    labels = [SHORT_NAMES.get(r["name"], r["name"]).replace(": ", "\n") for r in summary_rows]
    lfw_acc = [r["lfw_acc_10fold"] * 100 for r in summary_rows]
    closed_acc = [r["door_closed_top1"] * 100 for r in summary_rows]
    open_acc = [r["door_open_overall_acc"] * 100 for r in summary_rows]
    embed_ms = [r["embed_ms"] for r in summary_rows]

    x = np.arange(len(labels))
    w = 0.25
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=200, gridspec_kw={"width_ratios": [1.55, 1.0]})

    b1 = ax1.bar(x - w, lfw_acc, w, label="LFW 1:1 验证准确率", color="#3b82f6")
    b2 = ax1.bar(x, closed_acc, w, label="门禁闭集 Top-1 准确率", color="#10b981")
    b3 = ax1.bar(x + w, open_acc, w, label="门禁开放集综合准确率", color="#ef4444")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8, rotation=16, ha="right")
    ax1.set_ylim(35, 107)
    ax1.set_ylabel("准确率 (%)")
    ax1.set_title("各组对比模型识别性能汇总", fontsize=11.5, fontweight="bold")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5, loc="lower right")

    cols = [COLORS.get(r["name"], "#64748b") for r in summary_rows]
    bars_ms = ax2.bar(x, embed_ms, width=0.5, color=cols)
    for bar in bars_ms:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}ms",
                 ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.8, rotation=16, ha="right")
    ax2.set_ylim(0, max(embed_ms) * 1.25 + 2)
    ax2.set_ylabel("单张特征提取耗时 (ms, CPU)")
    ax2.set_title("CPU 特征提取推理延迟对比", fontsize=11.5, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "model_bar_summary.png"), bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(res_main: dict, split: dict, thr: float):
    """取前 10 位登记住户 + 陌生访客（第 10 类），绘制 11x11 开放集门禁混淆矩阵。"""
    k_show = 10
    n_cls = k_show + 1
    cm = np.zeros((n_cls, n_cls), dtype=int)

    for score, pred_s, true_s in zip(
        res_main["gen_max_scores"], res_main["gen_pred_slots"], res_main["gen_true_slots"]
    ):
        if true_s >= k_show:
            continue
        if score < thr:
            cm[true_s, k_show] += 1
        elif pred_s < k_show:
            cm[true_s, pred_s] += 1
        else:
            cm[true_s, k_show] += 1

    # 随机取 50 次陌生人刷脸记录计入第 k_show 行
    imp_sub_scores = res_main["imp_max_scores"][:60]
    imp_sub_preds = res_main["imp_pred_slots"][:60]
    for score, pred_s in zip(imp_sub_scores, imp_sub_preds):
        if score < thr:
            cm[k_show, k_show] += 1
        else:
            cm[k_show, min(int(pred_s), k_show - 1)] += 1

    short_ids = [str(split["enrolled_ids"][i]).split("_")[-1] for i in range(k_show)] + ["陌生人/拒识"]
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(7.6, 6.4), dpi=200)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="行归一化比例")
    ax.set_xticks(np.arange(n_cls))
    ax.set_yticks(np.arange(n_cls))
    ax.set_xticklabels(short_ids, rotation=38, ha="right", fontsize=8.5)
    ax.set_yticklabels(short_ids, fontsize=8.5)
    ax.set_xlabel("门禁系统预测输出类别", fontsize=10.5)
    ax.set_ylabel("真实来访人员身份", fontsize=10.5)
    ax.set_title(f"模拟门禁开放集混淆矩阵（前10位住户 + 陌生人拒识, τ={thr:.2f}）",
                 fontsize=11, fontweight="bold")

    for i in range(n_cls):
        for j in range(n_cls):
            val = cm[i, j]
            if val > 0:
                txt_col = "white" if cm_norm[i, j] > 0.55 else "#1e293b"
                ax.text(j, i, str(val), ha="center", va="center", color=txt_col, fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "confusion_matrix_door.png"), bbox_inches="tight")
    plt.close(fig)


def plot_eigenfaces(models: list[LoadedModel]):
    for m in models:
        if m.name == "m1_pca_lda":
            comps = m.model.pca.components_[:10]
            sz = m.model.img_size
            fig, axes = plt.subplots(2, 5, figsize=(9.5, 4.2), dpi=200)
            for idx, ax in enumerate(axes.flat):
                ef = comps[idx].reshape(sz, sz)
                ax.imshow(ef, cmap="gray")
                v_ratio = m.model.pca.explained_variance_ratio_[idx] * 100
                ax.set_title(f"特征脸 #{idx + 1} ({v_ratio:.1f}%)", fontsize=8.5)
                ax.axis("off")
            fig.suptitle("传统基线 M1 学习到的前 10 个主成分特征脸 (Eigenfaces)", fontsize=11.5, fontweight="bold")
            fig.tight_layout()
            fig.savefig(os.path.join(RESULTS, "eigenfaces_vis.png"), bbox_inches="tight")
            plt.close(fig)
            break


def plot_case_analysis(lfw_faces: np.ndarray, split: dict, res_main: dict, thr: float):
    """提取典型成功与失败案例（2 例成功 + 2 例失败），并排展示登记底库照与现场测试照。"""
    gen_probes = split["gen_probes"]
    gen_scores = res_main["gen_max_scores"]
    gen_preds = res_main["gen_pred_slots"]
    gen_trues = res_main["gen_true_slots"]
    imp_probes = split["imp_probes"]
    imp_scores = res_main["imp_max_scores"]
    imp_preds = res_main["imp_pred_slots"]

    cases = []
    # 1. 典型成功放行：住户正确识别（选一个具有姿态/表情变化、相似度在 thr+0.12 左右的真实样本）
    ok_gen = [
        i for i in range(len(gen_probes))
        if gen_scores[i] >= thr and gen_preds[i] == gen_trues[i]
    ]
    if ok_gen:
        mid = ok_gen[len(ok_gen) // 2]
        q_idx, slot = gen_probes[mid]
        g_idx = split["gallery_idx"][slot][0]
        cases.append((
            "成功案例 1：已登记住户跨姿态放行",
            lfw_faces[g_idx],
            lfw_faces[q_idx],
            f"底库住户: {split['enrolled_ids'][slot]}\n相似度: {gen_scores[mid]:.3f} ≥ τ({thr:.2f}) → 允许进入",
            "#16a34a",
        ))

    # 2. 典型成功拒识：陌生访客被准确拦截
    ok_imp = [i for i in range(len(imp_probes)) if imp_scores[i] < thr]
    if ok_imp:
        # 选一个相似度接近阈值但仍成功拒识的挑战样本
        hard_ok = sorted(ok_imp, key=lambda i: -imp_scores[i])
        pick = hard_ok[min(5, len(hard_ok) - 1)]
        q_idx = imp_probes[pick]
        near_slot = int(imp_preds[pick])
        g_idx = split["gallery_idx"][near_slot][0]
        cases.append((
            "成功案例 2：未登记陌生访客有效拒识",
            lfw_faces[g_idx],
            lfw_faces[q_idx],
            f"最相近住户: {split['enrolled_ids'][near_slot]}\n相似度: {imp_scores[pick]:.3f} < τ({thr:.2f}) → 拒绝进入",
            "#16a34a",
        ))

    # 3. 典型失败案例 A：已登记住户误拒（FRR 案例：大角度侧脸/遮挡/极端光照）
    fail_frr = sorted([i for i in range(len(gen_probes)) if gen_scores[i] < thr], key=lambda i: gen_scores[i])
    if fail_frr:
        pick = fail_frr[0]
        q_idx, slot = gen_probes[pick]
        g_idx = split["gallery_idx"][slot][0]
        cases.append((
            "失败案例 1（误拒 FRR）：姿态/遮挡差异过大",
            lfw_faces[g_idx],
            lfw_faces[q_idx],
            f"真实住户: {split['enrolled_ids'][slot]}\n相似度: {gen_scores[pick]:.3f} < τ({thr:.2f}) → 误判拒识",
            "#dc2626",
        ))

    # 4. 典型失败案例 B：陌生访客误识（FAR 案例：外貌高度相似或最高得分越界）
    fail_far = sorted([i for i in range(len(imp_probes)) if imp_scores[i] >= thr], key=lambda i: -imp_scores[i])
    if fail_far:
        pick = fail_far[0]
    else:
        pick = int(np.argmax(imp_scores))
    q_idx = imp_probes[pick]
    near_slot = int(imp_preds[pick])
    g_idx = split["gallery_idx"][near_slot][0]
    tag_far = "误判放行" if imp_scores[pick] >= thr else "临界高危样本"
    cases.append((
        f"失败/边界案例 2（误识风险 FAR）：相貌近似干扰",
        lfw_faces[g_idx],
        lfw_faces[q_idx],
        f"最相近住户: {split['enrolled_ids'][near_slot]}\n陌生人最高分: {imp_scores[pick]:.3f} (τ={thr:.2f}) → {tag_far}",
        "#dc2626",
    ))

    fig, axes = plt.subplots(len(cases), 2, figsize=(7.6, 2.5 * len(cases)), dpi=200)
    if len(cases) == 1:
        axes = np.array([axes])
    for row_i, (title, img_g, img_q, desc, col) in enumerate(cases):
        ax_g, ax_q = axes[row_i, 0], axes[row_i, 1]
        ax_g.imshow(img_g)
        ax_g.set_title(f"{title}\n[登记底库照片]", fontsize=9, fontweight="bold", color=col)
        ax_g.axis("off")

        ax_q.imshow(img_q)
        ax_q.set_title(f"[门禁抓拍测试照]\n{desc}", fontsize=8.5, color="#1e293b")
        ax_q.axis("off")

    fig.suptitle("模拟门禁系统典型成功与失败案例可视化分析", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "case_analysis.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    names = list_available_models()
    if not names:
        raise RuntimeError("未找到任何已训练模型，请先运行训练脚本")

    print(f"发现 {len(names)} 个已训练模型: {names}", flush=True)
    models = [load_model(n) for n in names]

    # 加载验证集（用于无泄漏标定 1:40 开放集门禁阈值）与 LFW 测试集
    Xv = np.load(os.path.join(DATA, "val_faces.npy"))
    yv = np.load(os.path.join(DATA, "val_labels.npy"))
    val_by_id: dict[int, list[int]] = {}
    for i, c in enumerate(yv):
        val_by_id.setdefault(int(c), []).append(i)
    val_door_split = build_openset_split(
        val_by_id, n_enrolled=35, n_strangers=25, max_imp_probes=5, seed=100
    )

    lfw_faces = np.load(os.path.join(DATA, "lfw_faces.npy"))
    lfw_pairs = np.load(os.path.join(DATA, "lfw_pairs.npy"))
    lfw_by_name: dict[str, list[int]] = {}
    with open(os.path.join(DATA, "lfw_meta.csv"), encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            lfw_by_name.setdefault(row["name"], []).append(int(row["idx"]))
    lfw_door_split = build_openset_split(lfw_by_name, n_enrolled=40, n_strangers=120, seed=42)
    print(
        f"[门禁开放集划分] LFW 登记住户={len(lfw_door_split['enrolled_ids'])}人 "
        f"(每人3张底库), 住户刷脸测试={len(lfw_door_split['gen_probes'])}次, "
        f"未登记陌生访客测试={len(lfw_door_split['imp_probes'])}次",
        flush=True,
    )

    detect_ms, embed_ms_map, match_ms = benchmark_latency(models, lfw_faces[0])
    print(f"[耗时基准] YuNet检测对齐={detect_ms:.2f}ms | 1:40检索={match_ms:.3f}ms", flush=True)

    roc_data = {}
    door_results = {}
    summary_rows = []

    for m in models:
        print(f"正在评测 {m.name} ...", flush=True)
        # 1) 在独立 CASIA 验证集上稳健标定 1:40 开放集门禁阈值
        val_embs = m.embed_batch(Xv, flip_tta=True)
        cal_thr = calibrate_door_threshold_on_val(val_embs, val_by_id, n_gallery=40)

        # 写回模型 summary.json 供前端自动加载推荐门禁阈值
        sum_path = os.path.join(ROOT, "checkpoints", m.name, "summary.json")
        if os.path.exists(sum_path):
            with open(sum_path, encoding="utf-8") as fp:
                sdata = json.load(fp)
            sdata["recommended_threshold"] = cal_thr
            with open(sum_path, "w", encoding="utf-8") as fp:
                json.dump(sdata, fp, indent=2, ensure_ascii=False)

        # 2) LFW 6,000 对 1:1 验证评测
        lfw_embs = m.embed_batch(lfw_faces, flip_tta=True)
        pair_scores = cosine_scores(lfw_embs, lfw_pairs[:, :2])
        acc_10f, std_10f, thr_1on1 = kfold_accuracy(pair_scores, lfw_pairs[:, 2], lfw_pairs[:, 3])
        v_met, (fpr, tpr, _) = verification_metrics(pair_scores, lfw_pairs[:, 2])
        roc_data[m.name] = (fpr, tpr, v_met["auc"])

        # 3) LFW 1:40 模拟宿舍门禁开放集评测（使用验证集标定阈值 cal_thr）
        lfw_open = eval_openset_embeddings(lfw_embs, lfw_door_split)
        at_cal = metrics_at_threshold(lfw_open, cal_thr)
        lfw_open["calibrated_threshold"] = cal_thr
        door_results[m.name] = lfw_open

        n_params_m = m.summary.get("n_params", 0) / 1e6 if m.kind == "torch" else 0.0
        train_min = m.summary.get("train_minutes", 0.0)

        row = {
            "name": m.name,
            "title": MODEL_LABELS.get(m.name, m.name),
            "short_name": SHORT_NAMES.get(m.name, m.name),
            "params_M": round(n_params_m, 2),
            "train_minutes": round(train_min, 2),
            "lfw_acc_10fold": round(acc_10f, 4),
            "lfw_acc_std": round(std_10f, 4),
            "lfw_auc": round(v_met["auc"], 4),
            "lfw_eer": round(v_met["eer"], 4),
            "lfw_tar_far1": round(v_met["tar@far=0.01"], 4),
            "lfw_tar_far10": round(v_met["tar@far=0.1"], 4),
            "door_closed_top1": round(lfw_open["closed_top1"], 4),
            "door_threshold": cal_thr,
            "door_far": round(at_cal["far"], 4),
            "door_frr": round(at_cal["frr"], 4),
            "door_eer": round(lfw_open["door_eer"], 4),
            "door_open_overall_acc": round(at_cal["open_overall_acc"], 4),
            "detect_ms": round(detect_ms, 2),
            "embed_ms": round(embed_ms_map[m.name], 2),
            "match_ms": round(match_ms, 3),
            "total_ms": round(detect_ms + embed_ms_map[m.name] + match_ms, 2),
        }
        summary_rows.append(row)
        print(
            f"  -> LFW 10-fold Acc={acc_10f * 100:.2f}% AUC={v_met['auc']:.4f} | "
            f"门禁闭集Top1={lfw_open['closed_top1'] * 100:.2f}% "
            f"开放集综合Acc={at_cal['open_overall_acc'] * 100:.2f}% "
            f"(FAR={at_cal['far'] * 100:.2f}%, FRR={at_cal['frr'] * 100:.2f}% @ τ={cal_thr:.2f}) | "
            f"耗时={row['total_ms']:.1f}ms",
            flush=True,
        )

    with open(os.path.join(RESULTS, "metrics_summary.json"), "w", encoding="utf-8") as fp:
        json.dump(
            {
                "models": summary_rows,
                "door_protocol": {
                    "n_enrolled_residents": len(lfw_door_split["enrolled_ids"]),
                    "enroll_shots_per_resident": 3,
                    "n_resident_probes": len(lfw_door_split["gen_probes"]),
                    "n_stranger_probes": len(lfw_door_split["imp_probes"]),
                },
            },
            fp,
            indent=2,
            ensure_ascii=False,
        )

    csv_path = os.path.join(RESULTS, "metrics_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(summary_rows[0].keys()))
        wr.writeheader()
        wr.writerows(summary_rows)

    main_name = "m5_resnet18_arcface" if "m5_resnet18_arcface" in door_results else names[-1]
    main_thr = door_results[main_name]["calibrated_threshold"]

    plot_training_curves(names)
    plot_roc_curves(roc_data)
    plot_far_frr_and_dist(door_results, main_name, main_thr)
    plot_model_bars(summary_rows)
    plot_confusion_matrix(door_results[main_name], lfw_door_split, main_thr)
    plot_eigenfaces(models)
    plot_case_analysis(lfw_faces, lfw_door_split, door_results[main_name], main_thr)
    print(f"=== 全部评估结果与图表已输出至 {RESULTS} ===", flush=True)


if __name__ == "__main__":
    main()
