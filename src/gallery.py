"""模拟宿舍门禁住户特征库与 SQLite 通行记录管理。

核心设计：
- 每位登记住户保存 1~5 张经五点对齐后的 112x112 人脸图像。
- 当切换不同识别模型（M1~M6）时，特征库自动使用对应模型提取每位住户的多图平均原型向量（L2 归一化）并缓存，
  保证各模型的特征空间严格自洽，支持前端实时对比不同模型在同一门禁图像上的识别决策。
"""
from __future__ import annotations

import datetime as dt
import os
import shutil
import sqlite3
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

from src.inference import LoadedModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_DIR = os.path.join(ROOT, "data", "dorm_db")


@dataclass
class Resident:
    resident_id: int
    name: str
    room: str
    student_id: str
    num_photos: int
    created_at: str
    avatar_path: str


class ResidentGallery:
    def __init__(self, db_dir: str = DEFAULT_DB_DIR):
        self.db_dir = db_dir
        self.res_dir = os.path.join(db_dir, "residents")
        self.db_path = os.path.join(db_dir, "dorm.sqlite")
        os.makedirs(self.res_dir, exist_ok=True)
        self._proto_cache: dict[str, tuple[list[Resident], np.ndarray]] = {}
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS residents (
                    resident_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    room TEXT NOT NULL,
                    student_id TEXT NOT NULL,
                    num_photos INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS access_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    source TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    threshold REAL NOT NULL,
                    decision TEXT NOT NULL,
                    matched_name TEXT NOT NULL,
                    matched_room TEXT NOT NULL,
                    similarity REAL NOT NULL,
                    total_ms REAL NOT NULL
                )
                """
            )

    def invalidate_cache(self):
        self._proto_cache.clear()

    def list_residents(self) -> list[Resident]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT resident_id, name, room, student_id, num_photos, created_at "
                "FROM residents ORDER BY resident_id ASC"
            ).fetchall()
        out = []
        for rid, name, room, sid, n_photos, created in rows:
            avatar = os.path.join(self.res_dir, f"res_{rid}", "0.png")
            out.append(
                Resident(
                    resident_id=rid,
                    name=name,
                    room=room,
                    student_id=sid,
                    num_photos=n_photos,
                    created_at=created,
                    avatar_path=avatar,
                )
            )
        return out

    def enroll_resident(
        self,
        name: str,
        room: str,
        student_id: str,
        aligned_faces: list[np.ndarray],
    ) -> int:
        if not aligned_faces:
            raise ValueError("登记至少需要 1 张有效人脸图像")
        now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO residents (name, room, student_id, num_photos, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (name.strip(), room.strip(), student_id.strip(), len(aligned_faces), now_str),
            )
            rid = int(cur.lastrowid)

        rdir = os.path.join(self.res_dir, f"res_{rid}")
        os.makedirs(rdir, exist_ok=True)
        for i, img in enumerate(aligned_faces):
            Image.fromarray(img).save(os.path.join(rdir, f"{i}.png"))
        self.invalidate_cache()
        return rid

    def delete_resident(self, resident_id: int):
        with self._conn() as conn:
            conn.execute("DELETE FROM residents WHERE resident_id = ?", (resident_id,))
        rdir = os.path.join(self.res_dir, f"res_{resident_id}")
        if os.path.isdir(rdir):
            shutil.rmtree(rdir)
        self.invalidate_cache()

    def clear_all_residents(self):
        with self._conn() as conn:
            conn.execute("DELETE FROM residents")
        if os.path.isdir(self.res_dir):
            shutil.rmtree(self.res_dir)
        os.makedirs(self.res_dir, exist_ok=True)
        self.invalidate_cache()

    def get_prototypes(self, loaded: LoadedModel) -> tuple[list[Resident], np.ndarray]:
        if loaded.name in self._proto_cache:
            return self._proto_cache[loaded.name]

        residents = self.list_residents()
        if not residents:
            empty = np.zeros((0, loaded.emb_dim), dtype=np.float32)
            self._proto_cache[loaded.name] = ([], empty)
            return [], empty

        protos = []
        valid_residents = []
        for res in residents:
            rdir = os.path.join(self.res_dir, f"res_{res.resident_id}")
            imgs = []
            if os.path.isdir(rdir):
                for fn in sorted(os.listdir(rdir)):
                    if fn.endswith(".png"):
                        imgs.append(np.array(Image.open(os.path.join(rdir, fn)).convert("RGB")))
            if not imgs:
                continue
            embs = loaded.embed_batch(np.stack(imgs, axis=0), flip_tta=True)
            proto = embs.mean(axis=0)
            proto = proto / (np.linalg.norm(proto) + 1e-8)
            protos.append(proto.astype(np.float32))
            valid_residents.append(res)

        mat = np.stack(protos, axis=0) if protos else np.zeros((0, loaded.emb_dim), dtype=np.float32)
        self._proto_cache[loaded.name] = (valid_residents, mat)
        return valid_residents, mat

    def match(
        self,
        loaded: LoadedModel,
        query_emb: np.ndarray,
        threshold: float,
        top_k: int = 5,
    ) -> dict:
        t0 = time.perf_counter()
        residents, mat = self.get_prototypes(loaded)
        if len(residents) == 0:
            return {
                "allowed": False,
                "decision": "拒绝进入（住户库为空）",
                "matched_resident": None,
                "best_score": 0.0,
                "top_candidates": [],
                "match_ms": (time.perf_counter() - t0) * 1000.0,
                "label_text": "未登记任何住户",
            }

        sims = mat @ query_emb.astype(np.float32)
        order = np.argsort(-sims)
        top_list = []
        for idx in order[:top_k]:
            r = residents[int(idx)]
            top_list.append(
                {
                    "resident_id": r.resident_id,
                    "name": r.name,
                    "room": r.room,
                    "student_id": r.student_id,
                    "similarity": float(sims[int(idx)]),
                    "avatar_path": r.avatar_path,
                }
            )

        best_idx = int(order[0])
        best_res = residents[best_idx]
        best_score = float(sims[best_idx])
        allowed = best_score >= threshold
        match_ms = (time.perf_counter() - t0) * 1000.0

        if allowed:
            decision = "允许进入"
            label_text = f"允许进入: {best_res.name} ({best_score:.2f})"
        else:
            decision = "拒绝进入（陌生人/未达阈值）"
            label_text = f"拒绝进入: 陌生访客 (最高 {best_score:.2f})"

        return {
            "allowed": allowed,
            "decision": decision,
            "matched_resident": best_res if allowed else None,
            "best_candidate": best_res,
            "best_score": best_score,
            "top_candidates": top_list,
            "match_ms": match_ms,
            "label_text": label_text,
        }

    def log_access(
        self,
        source: str,
        model_name: str,
        threshold: float,
        decision: str,
        matched_name: str,
        matched_room: str,
        similarity: float,
        total_ms: float,
    ):
        now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO access_logs
                (timestamp, source, model_name, threshold, decision, matched_name, matched_room, similarity, total_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_str,
                    source,
                    model_name,
                    float(threshold),
                    decision,
                    matched_name,
                    matched_room,
                    float(similarity),
                    float(total_ms),
                ),
            )

    def get_logs(self, limit: int = 200, decision_filter: str = "全部") -> list[dict]:
        q = (
            "SELECT log_id, timestamp, source, model_name, threshold, decision, "
            "matched_name, matched_room, similarity, total_ms FROM access_logs "
        )
        params: list = []
        if decision_filter == "允许进入":
            q += "WHERE decision LIKE '允许进入%' "
        elif decision_filter == "拒绝进入":
            q += "WHERE decision LIKE '拒绝进入%' "
        q += "ORDER BY log_id DESC LIMIT ?"
        params.append(limit)
        with self._conn() as conn:
            rows = conn.execute(q, params).fetchall()
        keys = [
            "编号",
            "时间",
            "输入来源",
            "识别模型",
            "阈值",
            "门禁决策",
            "匹配姓名",
            "宿舍房号",
            "余弦相似度",
            "总耗时(ms)",
        ]
        return [dict(zip(keys, r)) for r in rows]

    def clear_logs(self):
        with self._conn() as conn:
            conn.execute("DELETE FROM access_logs")
