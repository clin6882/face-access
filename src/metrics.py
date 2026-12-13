"""评估指标：人脸验证（1:1）与门禁（1:N 开放集）。"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def cosine_scores(emb: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """emb 已 L2 归一化；pairs 前两列为下标。"""
    return np.sum(emb[pairs[:, 0]] * emb[pairs[:, 1]], axis=1)


def best_threshold(scores, labels):
    """在给定数据上找使准确率最高的阈值。"""
    order = np.sort(np.unique(scores))
    cand = np.concatenate([[order[0] - 1e-6], (order[:-1] + order[1:]) / 2, [order[-1] + 1e-6]]) \
        if len(order) > 1 else order
    if len(cand) > 2000:
        cand = np.quantile(scores, np.linspace(0, 1, 2001))
    accs = [np.mean((scores >= t) == labels) for t in cand]
    k = int(np.argmax(accs))
    return float(cand[k]), float(accs[k])


def verification_metrics(scores, labels):
    labels = np.asarray(labels).astype(int)
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1 - tpr
    k = int(np.nanargmin(np.abs(fnr - fpr)))
    out = {
        "auc": float(roc_auc_score(labels, scores)),
        "eer": float((fpr[k] + fnr[k]) / 2),
        "best_acc": best_threshold(scores, labels)[1],
    }
    for far in (1e-1, 1e-2, 1e-3):
        ok = np.flatnonzero(fpr <= far)
        out[f"tar@far={far:g}"] = float(tpr[ok[-1]]) if len(ok) else 0.0
    return out, (fpr, tpr, thr)


def kfold_accuracy(scores, labels, folds):
    """LFW 标准协议：在 9 折上选阈值，在剩下 1 折上测准确率，10 次取平均。"""
    accs, ths = [], []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        t, _ = best_threshold(scores[tr], labels[tr])
        accs.append(np.mean((scores[te] >= t) == labels[te]))
        ths.append(t)
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(ths))


def make_pairs(labels: np.ndarray, n_pos: int, n_neg: int, seed: int = 0) -> np.ndarray:
    """从带身份标签的集合中随机采样同人 / 不同人对，返回 (n, 3)：i, j, same。"""
    rng = np.random.default_rng(seed)
    by_id = {}
    for i, y in enumerate(labels):
        by_id.setdefault(int(y), []).append(i)
    ids = [k for k, v in by_id.items() if len(v) >= 2]
    pos = set()
    while len(pos) < n_pos:
        c = by_id[ids[rng.integers(len(ids))]]
        i, j = rng.choice(len(c), 2, replace=False)
        pos.add((min(c[i], c[j]), max(c[i], c[j])))
    neg = set()
    n = len(labels)
    while len(neg) < n_neg:
        i, j = rng.integers(n, size=2)
        if labels[i] != labels[j]:
            neg.add((min(i, j), max(i, j)))
    p = [(i, j, 1) for i, j in pos] + [(i, j, 0) for i, j in neg]
    return np.array(p, dtype=np.int64)
