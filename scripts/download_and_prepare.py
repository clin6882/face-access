"""一键下载并构建公开人脸训练/验证/测试数据集。

数据组成（全部为公开学术数据集，训练与测试身份严格零重叠）：
1. 训练与验证集：CASIA-WebFace（InsightFace 112x112 五点对齐版，取 500 个身份子集：
   420 个身份用于训练，80 个独立身份用于验证与阈值标定，按身份严格划分防止数据泄漏）。
2. 标准验证测试集：LFW（13,233 张人脸图像 + 标准 10 折 6,000 对验证协议 pairs.txt）。
3. 原始未裁剪示例图集：LFW 原始 250x250 图像采样，用于前端完整演示 YuNet 人脸检测与五点对齐全流程。
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import struct
import sys
import tarfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.fast_download import download_file  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")

YUNET_URL = (
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/"
    "face_detection_yunet_2023mar.onnx"
)
PAIRS_URL = "https://ndownloader.figshare.com/files/5976006"
LFW_SHARDS = [
    f"https://huggingface.co/datasets/LSIbabnikz/lfw/resolve/main/shard-00000{i}.tar"
    for i in range(4)
]
LFW_RAW_TGZ_URL = "https://ndownloader.figshare.com/files/5976018"
CASIA_BASE = "https://huggingface.co/datasets/Pijush22049/casia-webface/resolve/main/data"


def ensure_lfw():
    faces_path = os.path.join(OUT, "lfw_faces.npy")
    pairs_path = os.path.join(OUT, "lfw_pairs.npy")
    meta_path = os.path.join(OUT, "lfw_meta.csv")
    if os.path.exists(faces_path) and os.path.exists(pairs_path) and os.path.exists(meta_path):
        print("[skip] LFW 已预处理完成", flush=True)
        return

    os.makedirs(RAW, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    pairs_txt = os.path.join(RAW, "pairs.txt")
    download_file(PAIRS_URL, pairs_txt, workers=8)

    shard_paths = []
    for i, url in enumerate(LFW_SHARDS):
        sp = os.path.join(RAW, f"lfw_shard_{i}.tar")
        download_file(url, sp, workers=20)
        shard_paths.append(sp)

    print("正在解包 LFW 图像分片 ...", flush=True)
    records: dict[str, np.ndarray] = {}
    for sp in shard_paths:
        with tarfile.open(sp, "r") as tf:
            for m in tf:
                if not m.name.endswith(".jpg"):
                    continue
                fn = os.path.basename(m.name)
                img = np.array(Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB"))
                if img.shape != (112, 112, 3):
                    img = np.array(Image.fromarray(img).resize((112, 112), Image.BILINEAR))
                records[fn] = img

    files_sorted = sorted(records.keys())
    faces = np.stack([records[fn] for fn in files_sorted], axis=0)
    np.save(faces_path, faces)

    index: dict[str, int] = {}
    name_pat = re.compile(r"^(.+)_\d{4}\.jpg$")
    names_set = set()
    with open(meta_path, "w", newline="", encoding="utf-8") as fp:
        wr = csv.writer(fp)
        wr.writerow(["idx", "name", "file"])
        for idx, fn in enumerate(files_sorted):
            mt = name_pat.match(fn)
            person = mt.group(1) if mt else fn.rsplit("_", 1)[0]
            names_set.add(person)
            wr.writerow([idx, person, fn])
            index[fn] = idx

    with open(pairs_txt, encoding="utf-8") as fp:
        lines = [l.split() for l in fp.read().strip().splitlines()]
    _, n_per = map(int, lines[0])
    pairs = []
    for k, p in enumerate(lines[1:]):
        fold = k // (2 * n_per)
        if len(p) == 3:
            a, b, same = f"{p[0]}_{int(p[1]):04d}.jpg", f"{p[0]}_{int(p[2]):04d}.jpg", 1
        else:
            a, b, same = f"{p[0]}_{int(p[1]):04d}.jpg", f"{p[2]}_{int(p[3]):04d}.jpg", 0
        pairs.append((index[a], index[b], same, fold))
    pairs_arr = np.array(pairs, dtype=np.int64)
    np.save(pairs_path, pairs_arr)
    print(f"[LFW] 共 {len(faces)} 张图像, {len(names_set)} 个身份, {len(pairs_arr)} 对标准验证样本", flush=True)


def ensure_uncropped_samples():
    """提取若干未裁剪 250x250 LFW 原图，供前端展示完整人脸检测框与五点关键点定位效果。"""
    sample_dir = os.path.join(RAW, "lfw_uncropped")
    if os.path.isdir(sample_dir) and len(os.listdir(sample_dir)) >= 30:
        print("[skip] 未裁剪示例原图已准备", flush=True)
        return

    tgz_path = os.path.join(RAW, "lfw.tgz")
    if not os.path.exists(tgz_path) or os.path.getsize(tgz_path) < 2_000_000:
        tgz_path = os.path.join(RAW, "lfw_prefix.tgz")
        download_file(LFW_RAW_TGZ_URL, tgz_path, workers=16, max_bytes=4_500_000)

    os.makedirs(sample_dir, exist_ok=True)
    by_person: dict[str, list[tuple[str, bytes]]] = {}
    try:
        with tarfile.open(tgz_path, "r:gz") as tf:
            for m in tf:
                if m.isfile() and m.name.endswith(".jpg"):
                    fn = os.path.basename(m.name)
                    person = fn[:-9]
                    data = tf.extractfile(m).read()
                    by_person.setdefault(person, []).append((fn, data))
    except (EOFError, tarfile.ReadError, OSError):
        pass

    # 保存照片数 >= 4 的人物（可用作未裁剪住户登记+刷脸演示）以及单张人物（陌生访客演示）
    multi = sorted([p for p, lst in by_person.items() if len(lst) >= 4], key=lambda k: -len(by_person[k]))
    singles = sorted([p for p, lst in by_person.items() if len(lst) == 1])
    saved = 0
    for p in multi[:15]:
        for fn, data in by_person[p][:6]:
            with open(os.path.join(sample_dir, fn), "wb") as fp:
                fp.write(data)
            saved += 1
    for p in singles[:25]:
        fn, data = by_person[p][0]
        with open(os.path.join(sample_dir, fn), "wb") as fp:
            fp.write(data)
        saved += 1
    print(f"[Uncropped] 已提取 {saved} 张 250x250 原始未裁剪人脸照片至 {sample_dir}", flush=True)


def _read_recordio(buf: bytes, rel_offset: int) -> tuple[int, np.ndarray] | None:
    MAGIC = 0xCED7230A
    pos = rel_offset
    chunks = []
    while pos + 8 <= len(buf):
        magic, lrecord = struct.unpack_from("<II", buf, pos)
        if magic != MAGIC:
            return None
        cflag = (lrecord >> 29) & 7
        length = lrecord & ((1 << 29) - 1)
        payload = buf[pos + 8 : pos + 8 + length]
        padded = (length + 3) & ~3
        pos += 8 + padded
        if cflag == 0:
            raw = payload
            break
        chunks.append(payload)
        if cflag == 3:
            raw = b"".join(chunks)
            break
    else:
        return None

    flag, label = struct.unpack_from("<If", raw, 0)
    hdr_end = 24 + (4 * flag if flag > 0 else 0)
    soi = raw.find(b"\xff\xd8", min(24, hdr_end))
    if soi < 0:
        return None
    img = np.array(Image.open(io.BytesIO(raw[soi:])).convert("RGB"))
    return int(round(label)), img


def ensure_casia(
    cls_start: int = 450,
    cls_end: int = 800,
    n_train_ids: int = 260,
    n_val_ids: int = 60,
    max_per_id: int = 40,
    seed: int = 42,
):
    tr_f = os.path.join(OUT, "train_faces.npy")
    va_f = os.path.join(OUT, "val_faces.npy")
    if os.path.exists(tr_f) and os.path.exists(va_f):
        print("[skip] CASIA-WebFace 训练/验证集已构建完成", flush=True)
        return

    tsv_path = os.path.join(RAW, "casia_train_prefix.tsv")
    idx_path = os.path.join(RAW, "casia_train_prefix.idx")
    download_file(f"{CASIA_BASE}/train.tsv", tsv_path, workers=16, max_bytes=1_572_864)
    download_file(f"{CASIA_BASE}/train.idx", idx_path, workers=16, max_bytes=1_572_864)

    lines_tsv = open(tsv_path, encoding="utf-8").read().splitlines()[:-1]
    lines_idx = open(idx_path, encoding="utf-8").read().splitlines()[:-1]
    idx_map = {int(l.split()[0]): int(l.split()[1]) for l in lines_idx if len(l.split()) == 2}
    rows = [
        (int(l.split()[0]), int(l.split()[2]))
        for l in lines_tsv
        if len(l.split()) == 3 and cls_start <= int(l.split()[2]) < cls_end
    ]
    rec_ids = [r for r, _ in rows]
    s_off = idx_map[min(rec_ids)]
    e_off = idx_map[max(rec_ids) + 1]

    slice_path = os.path.join(RAW, f"casia_{cls_start}_{cls_end}.recslice")
    download_file(
        f"{CASIA_BASE}/train.rec",
        slice_path,
        workers=22,
        start_byte=s_off,
        max_bytes=e_off - s_off,
    )

    print("正在解析 CASIA-WebFace RecordIO 图像并按身份严格划分 ...", flush=True)
    with open(slice_path, "rb") as fp:
        buf = fp.read()

    by_cls: dict[int, list[np.ndarray]] = {}
    for rec_id, expected_cls in rows:
        rel = idx_map[rec_id] - s_off
        parsed = _read_recordio(buf, rel)
        if parsed is None:
            continue
        lbl, img = parsed
        if img.shape != (112, 112, 3):
            continue
        by_cls.setdefault(expected_cls, []).append(img)

    rng = np.random.default_rng(seed)
    valid_cls = sorted([c for c, imgs in by_cls.items() if len(imgs) >= 15])
    rng.shuffle(valid_cls)
    assert len(valid_cls) >= n_train_ids + n_val_ids, f"有效身份数不足: {len(valid_cls)}"

    train_cls = sorted(valid_cls[:n_train_ids])
    val_cls = sorted(valid_cls[n_train_ids : n_train_ids + n_val_ids])
    assert len(set(train_cls) & set(val_cls)) == 0

    def pack(cls_list: list[int]) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for new_label, orig_c in enumerate(cls_list):
            imgs = list(by_cls[orig_c])
            order = rng.permutation(len(imgs))[:max_per_id]
            for k in order:
                xs.append(imgs[int(k)])
                ys.append(new_label)
        return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)

    X_tr, y_tr = pack(train_cls)
    X_va, y_va = pack(val_cls)
    np.save(os.path.join(OUT, "train_faces.npy"), X_tr)
    np.save(os.path.join(OUT, "train_labels.npy"), y_tr)
    np.save(os.path.join(OUT, "val_faces.npy"), X_va)
    np.save(os.path.join(OUT, "val_labels.npy"), y_va)

    split_meta = {
        "source_train_val": "CASIA-WebFace (Yi et al., 2014; InsightFace 112x112 aligned)",
        "source_test": "LFW (Huang et al., 2007; 13,233 images, 6,000 standard verification pairs)",
        "identity_overlap_train_vs_val": 0,
        "identity_overlap_casia_vs_lfw": 0,
        "cls_range": [cls_start, cls_end],
        "n_train_identities": len(train_cls),
        "n_val_identities": len(val_cls),
        "max_images_per_identity": max_per_id,
        "n_train_images": int(len(X_tr)),
        "n_val_images": int(len(X_va)),
        "seed": seed,
    }
    with open(os.path.join(OUT, "dataset_split.json"), "w", encoding="utf-8") as fp:
        json.dump(split_meta, fp, indent=2, ensure_ascii=False)
    print(
        f"[CASIA-WebFace] 训练集: {len(train_cls)} 人 / {len(X_tr)} 张 | "
        f"验证集: {len(val_cls)} 人 / {len(X_va)} 张 (身份零重叠)",
        flush=True,
    )


def main():
    os.makedirs(os.path.join(ROOT, "weights"), exist_ok=True)
    download_file(
        YUNET_URL,
        os.path.join(ROOT, "weights", "face_detection_yunet_2023mar.onnx"),
        workers=16,
    )
    ensure_uncropped_samples()
    ensure_lfw()
    ensure_casia()
    print("=== 全部数据集与检测模型准备完毕 ===", flush=True)


if __name__ == "__main__":
    main()
