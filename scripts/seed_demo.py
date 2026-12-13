"""初始化模拟宿舍门禁演示数据库与一键测试样本库。

使用公开 LFW 未裁剪原图构建 10~12 位模拟宿舍住户（每人取 3 张照片经 YuNet 检测对齐后登记入库），
同时留出这些住户未登记的另外照片（正样本测试）与未登记人员照片（陌生访客测试），
供前端界面一键体验完整“检测 -> 五点对齐 -> 特征提取 -> 门禁比对 -> 允许/拒绝”流程。
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys

from PIL import Image
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.align import FaceAligner, read_rgb  # noqa: E402
from src.gallery import DEFAULT_DB_DIR, ResidentGallery  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_UNCROPPED = os.path.join(ROOT, "data", "raw", "lfw_uncropped")
DATA_PROC = os.path.join(ROOT, "data", "processed")
SAMPLE_DIR = os.path.join(DEFAULT_DB_DIR, "demo_samples")

ROOMS = [
    "北1栋-201", "北1栋-202", "北1栋-305", "北2栋-108",
    "北2栋-412", "北3栋-206", "南1栋-301", "南1栋-502",
    "南2栋-210", "南2栋-409", "东1栋-105", "东2栋-318",
]


def seed_demo_database(force: bool = True) -> dict:
    gallery = ResidentGallery(DEFAULT_DB_DIR)
    if not force and len(gallery.list_residents()) > 0:
        return {"enrolled": len(gallery.list_residents())}

    gallery.clear_all_residents()
    gallery.clear_logs()
    if os.path.isdir(SAMPLE_DIR):
        shutil.rmtree(SAMPLE_DIR)
    os.makedirs(SAMPLE_DIR, exist_ok=True)

    aligner = FaceAligner()
    samples_manifest = []
    enrolled_count = 0

    # 优先使用未裁剪 250x250 原图构建演示库，以便前端完整呈现人脸框与五点定位
    by_person: dict[str, list[str]] = {}
    if os.path.isdir(RAW_UNCROPPED):
        for fn in sorted(os.listdir(RAW_UNCROPPED)):
            if fn.endswith(".jpg"):
                person = fn[:-9]
                by_person.setdefault(person, []).append(os.path.join(RAW_UNCROPPED, fn))

    multi = sorted([p for p, lst in by_person.items() if len(lst) >= 4], key=lambda k: -len(by_person[k]))
    singles = sorted([p for p, lst in by_person.items() if len(lst) == 1])

    for idx, person in enumerate(multi[:10]):
        paths = by_person[person]
        enroll_aligned = []
        used_enroll = 0
        probe_candidates = []
        for p in paths:
            rgb = read_rgb(p)
            fc = aligner.central_face(rgb)
            if fc is None:
                continue
            if used_enroll < 3:
                enroll_aligned.append(fc)
                used_enroll += 1
            else:
                probe_candidates.append(p)
        if len(enroll_aligned) >= 2 and probe_candidates:
            room = ROOMS[enrolled_count % len(ROOMS)]
            sid = f"2026{1001 + enrolled_count:04d}"
            disp_name = person.replace("_", " ")
            gallery.enroll_resident(disp_name, room, sid, enroll_aligned)
            enrolled_count += 1

            # 保存 1 张该住户未参与登记的原图作为前端正样本测试照
            dst_fn = f"resident_{enrolled_count:02d}_{ os.path.basename(probe_candidates[0]) }"
            shutil.copyfile(probe_candidates[0], os.path.join(SAMPLE_DIR, dst_fn))
            samples_manifest.append(
                {
                    "label": f"[已登记住户] {disp_name} ({room}) - 未入库新抓拍照",
                    "type": "resident",
                    "expected_name": disp_name,
                    "file": dst_fn,
                }
            )

    # 若未裁剪多图人数不足 10 人，用已对齐 LFW 补充登记住户
    lfw_faces_p = os.path.join(DATA_PROC, "lfw_faces.npy")
    lfw_meta_p = os.path.join(DATA_PROC, "lfw_meta.csv")
    already_names = {r.name.replace(" ", "_") for r in gallery.list_residents()}
    if enrolled_count < 10 and os.path.exists(lfw_faces_p) and os.path.exists(lfw_meta_p):
        lfw_faces = np.load(lfw_faces_p)
        lfw_by_name: dict[str, list[int]] = {}
        with open(lfw_meta_p, encoding="utf-8") as fp:
            for row in csv.DictReader(fp):
                lfw_by_name.setdefault(row["name"], []).append(int(row["idx"]))
        cand = sorted(
            [p for p, idxs in lfw_by_name.items() if len(idxs) >= 6 and p not in already_names],
            key=lambda k: -len(lfw_by_name[k]),
        )
        for person in cand:
            if enrolled_count >= 10:
                break
            idxs = lfw_by_name[person]
            room = ROOMS[enrolled_count % len(ROOMS)]
            sid = f"2026{1001 + enrolled_count:04d}"
            disp_name = person.replace("_", " ")
            gallery.enroll_resident(disp_name, room, sid, [lfw_faces[i] for i in idxs[:3]])
            enrolled_count += 1
            # 导出第 4 张为测试图像（加边距以便 YuNet 检测）
            pad_img = np.pad(lfw_faces[idxs[3]], ((36, 36), (36, 36), (0, 0)), mode="edge")
            dst_fn = f"resident_{enrolled_count:02d}_{person}.jpg"
            Image.fromarray(pad_img).save(os.path.join(SAMPLE_DIR, dst_fn), quality=95)
            samples_manifest.append(
                {
                    "label": f"[已登记住户] {disp_name} ({room}) - 未入库新抓拍照",
                    "type": "resident",
                    "expected_name": disp_name,
                    "file": dst_fn,
                }
            )

    # 添加 6 张未登记外来陌生访客测试原图
    stranger_added = 0
    for person in singles:
        if stranger_added >= 6:
            break
        p = by_person[person][0]
        if aligner.central_face(read_rgb(p)) is None:
            continue
        disp_name = person.replace("_", " ")
        dst_fn = f"stranger_{stranger_added + 1:02d}_{os.path.basename(p)}"
        shutil.copyfile(p, os.path.join(SAMPLE_DIR, dst_fn))
        samples_manifest.append(
            {
                "label": f"[未登记外来访客] {disp_name} - 陌生人拒识测试",
                "type": "stranger",
                "expected_name": "陌生访客",
                "file": dst_fn,
            }
        )
        stranger_added += 1

    with open(os.path.join(SAMPLE_DIR, "manifest.json"), "w", encoding="utf-8") as fp:
        json.dump(samples_manifest, fp, indent=2, ensure_ascii=False)
    print(f"[Demo DB] 已初始化 {enrolled_count} 位模拟宿舍住户及 {len(samples_manifest)} 张测试样本", flush=True)
    return {"enrolled": enrolled_count, "samples": len(samples_manifest)}


if __name__ == "__main__":
    seed_demo_database(force=True)
