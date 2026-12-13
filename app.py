"""基于人脸识别的模拟宿舍门禁系统 —— Streamlit 可交互前端界面。

运行方式：
  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from scripts.seed_demo import SAMPLE_DIR, seed_demo_database
from src.align import FaceAligner, read_rgb
from src.gallery import DEFAULT_DB_DIR, ResidentGallery
from src.inference import (
    MODEL_LABELS,
    LoadedModel,
    draw_annotated_image,
    list_available_models,
    load_model,
    timed_detect_and_embed,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")

st.set_page_config(
    page_title="智慧宿舍人脸识别模拟门禁系统",
    page_icon="🚪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .gate-pass {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border-left: 6px solid #16a34a;
        padding: 16px 20px;
        border-radius: 10px;
        margin-bottom: 12px;
    }
    .gate-deny {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border-left: 6px solid #dc2626;
        padding: 16px 20px;
        border-radius: 10px;
        margin-bottom: 12px;
    }
    .gate-warn {
        background: #fffbeb;
        border-left: 6px solid #d97706;
        padding: 14px 18px;
        border-radius: 10px;
        margin-bottom: 12px;
    }
    .gate-title-pass { color: #15803d; font-size: 1.45rem; font-weight: 800; margin: 0; }
    .gate-title-deny { color: #b91c1c; font-size: 1.45rem; font-weight: 800; margin: 0; }
    .gate-sub { color: #334155; font-size: 0.96rem; margin-top: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_aligner() -> FaceAligner:
    return FaceAligner(score_threshold=0.55)


@st.cache_resource
def get_cached_model(model_name: str) -> LoadedModel:
    return load_model(model_name)


def get_gallery() -> ResidentGallery:
    if "gallery" not in st.session_state:
        g = ResidentGallery(DEFAULT_DB_DIR)
        if len(g.list_residents()) == 0:
            seed_demo_database(force=True)
            g = ResidentGallery(DEFAULT_DB_DIR)
        st.session_state["gallery"] = g
    return st.session_state["gallery"]


def plot_topk_bar(candidates: list[dict], threshold: float):
    fig, ax = plt.subplots(figsize=(5.6, 2.7), dpi=160)
    if not candidates:
        ax.text(0.5, 0.5, "住户库为空", ha="center", va="center")
        ax.axis("off")
        return fig

    rev = list(reversed(candidates))
    names = [f"{c['name']} ({c['room']})" for c in rev]
    scores = [c["similarity"] for c in rev]
    colors = ["#16a34a" if s >= threshold else "#94a3b8" for s in scores]

    y = np.arange(len(rev))
    bars = ax.barh(y, scores, color=colors, height=0.58)
    ax.axvline(threshold, color="#dc2626", linestyle="--", linewidth=1.8, label=f"判决阈值 τ={threshold:.2f}")
    for bar, s in zip(bars, scores):
        ax.text(max(s + 0.015, 0.02), bar.get_y() + bar.get_height() / 2, f"{s:.3f}",
                va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlim(min(-0.05, min(scores) - 0.05), max(0.95, max(scores) + 0.12))
    ax.set_xlabel("余弦相似度 (Cosine Similarity)", fontsize=9)
    ax.set_title("Top-K 候选登记住户相似度排行", fontsize=10, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def main():
    st.title("🚪 基于人脸识别的模拟宿舍门禁系统")
    st.caption(
        "《人工智能导论》课程设计 · 支持多模型切换（传统 PCA+LDA / 从零训练 CNN / 预训练微调 / ArcFace 度量学习）、"
        "五点对齐、开放集陌生人拒识与通行记录审计"
    )

    avail_models = list_available_models()
    if not avail_models:
        st.error("当前尚未检测到已训练的模型权重（checkpoints/），请先运行 `python scripts/run_all_experiments.py`。")
        return

    gallery = get_gallery()
    aligner = get_aligner()

    default_idx = avail_models.index("m5_resnet18_arcface") if "m5_resnet18_arcface" in avail_models else len(avail_models) - 1

    with st.sidebar:
        st.header("⚙️ 门禁系统控制台")
        sel_model_name = st.selectbox(
            "选择后端识别模型",
            options=avail_models,
            index=default_idx,
            format_func=lambda k: MODEL_LABELS.get(k, k),
        )
        loaded_model = get_cached_model(sel_model_name)

        if st.session_state.get("last_model_for_thr") != sel_model_name:
            st.session_state["last_model_for_thr"] = sel_model_name
            st.session_state["thr_slider"] = float(round(loaded_model.default_threshold, 2))

        threshold = st.slider(
            "开放集相似度判决阈值 (τ)",
            min_value=0.05,
            max_value=0.85,
            step=0.01,
            key="thr_slider",
            help="当最大余弦相似度 ≥ τ 时判定为已登记住户并放行；否则判定为陌生访客并拒绝进入。",
        )
        if st.button("↺ 恢复当前模型标定阈值", use_container_width=True):
            st.session_state["thr_slider"] = float(round(loaded_model.default_threshold, 2))
            st.rerun()

        st.divider()
        residents = gallery.list_residents()
        c1, c2 = st.columns(2)
        c1.metric("已登记住户", f"{len(residents)} 人")
        c2.metric("特征维度", f"{loaded_model.emb_dim} 维")

        val_auc = loaded_model.summary.get("best_val_auc")
        if val_auc:
            st.caption(f"当前模型验证集 AUC：**{val_auc:.4f}** | 推荐阈值：**{loaded_model.default_threshold:.2f}**")

        st.divider()
        if st.button("🔄 重置并载入默认演示住户库", use_container_width=True):
            res_info = seed_demo_database(force=True)
            gallery.invalidate_cache()
            st.success(f"已重置演示库（{res_info['enrolled']} 位住户）")
            st.rerun()

    tab_gate, tab_enroll, tab_logs, tab_exp = st.tabs(
        [
            "🚪 门禁刷脸通行",
            "📝 住户模拟登记与名册",
            "📋 识别记录审计",
            "📊 对比实验与性能分析",
        ]
    )

    # ===================== Tab 1: 门禁刷脸通行 =====================
    with tab_gate:
        col_in, col_out = st.columns([1.0, 1.25], gap="large")
        input_rgb: np.ndarray | None = None
        source_tag = ""

        with col_in:
            st.subheader("1. 采集门禁图像")
            mode = st.radio(
                "选择图像输入方式",
                options=["示例抓拍测试库（一键体验）", "上传本地照片", "摄像头实时拍照"],
                horizontal=True,
            )

            if mode == "示例抓拍测试库（一键体验）":
                manifest_p = os.path.join(SAMPLE_DIR, "manifest.json")
                manifest = []
                if os.path.exists(manifest_p):
                    with open(manifest_p, encoding="utf-8") as fp:
                        manifest = json.load(fp)
                if manifest:
                    sel_sample = st.selectbox(
                        "选择测试抓拍图像（含住户未入库新照片与外部陌生访客照片）",
                        options=manifest,
                        format_func=lambda d: d["label"],
                    )
                    sp = os.path.join(SAMPLE_DIR, sel_sample["file"])
                    if os.path.exists(sp):
                        input_rgb = read_rgb(sp)
                        source_tag = f"测试样本:{sel_sample['file']}"
                else:
                    st.info("未找到示例样本，请点击左侧“重置并载入默认演示住户库”。")

            elif mode == "上传本地照片":
                up = st.file_uploader("上传单人或多人照片 (JPG / PNG / WEBP)", type=["jpg", "jpeg", "png", "webp"])
                if up is not None:
                    input_rgb = np.array(Image.open(io.BytesIO(up.getvalue())).convert("RGB"))
                    source_tag = f"图片上传:{up.name}"

            else:
                cam = st.camera_input("请正对摄像头点击拍照进行门禁识别")
                if cam is not None:
                    input_rgb = np.array(Image.open(io.BytesIO(cam.getvalue())).convert("RGB"))
                    source_tag = "摄像头抓拍"

            auto_log = st.checkbox("自动将本次识别结果写入门禁通行日志", value=True)

        with col_out:
            st.subheader("2. 门禁实时识别与通行决策")
            if input_rgb is None:
                st.info("👈 请在左侧选择示例测试照片、上传本地人脸图像或使用摄像头拍照。")
            else:
                faces, embs, timing = timed_detect_and_embed(aligner, loaded_model, input_rgb, max_faces=5)
                if not faces:
                    st.markdown(
                        '<div class="gate-warn"><b>⚠️ 未检测到清晰人脸</b><br/>'
                        "请调整光线与面部角度，确保五官无严重遮挡后重试。</div>",
                        unsafe_allow_html=True,
                    )
                    st.image(input_rgb, caption="原始输入图像（未检出人脸）", width=340)
                    if auto_log:
                        dedup_key = f"{source_tag}|none|{sel_model_name}|{threshold:.2f}"
                        if st.session_state.get("last_logged_key") != dedup_key:
                            st.session_state["last_logged_key"] = dedup_key
                            gallery.log_access(
                                source_tag, sel_model_name, threshold, "未检出人脸", "-", "-", 0.0, timing["detect_ms"]
                            )
                else:
                    decisions = [gallery.match(loaded_model, emb, threshold, top_k=5) for emb in embs]
                    annotated = draw_annotated_image(input_rgb, faces, decisions)
                    primary = decisions[0]
                    total_ms = timing["detect_ms"] + timing["embed_ms"] + primary["match_ms"]

                    if auto_log:
                        dedup_key = f"{source_tag}|{sel_model_name}|{threshold:.2f}|{primary['best_score']:.4f}"
                        if st.session_state.get("last_logged_key") != dedup_key:
                            st.session_state["last_logged_key"] = dedup_key
                            m_res = primary["matched_resident"]
                            gallery.log_access(
                                source=source_tag,
                                model_name=SHORT_TAG(sel_model_name),
                                threshold=threshold,
                                decision="允许进入" if primary["allowed"] else "拒绝进入",
                                matched_name=m_res.name if m_res else f"陌生访客(最接近:{primary['best_candidate'].name})" if primary.get("best_candidate") else "-",
                                matched_room=m_res.room if m_res else "-",
                                similarity=round(primary["best_score"], 4),
                                total_ms=round(total_ms, 2),
                            )

                    if primary["allowed"]:
                        r = primary["matched_resident"]
                        st.markdown(
                            f'<div class="gate-pass">'
                            f'<p class="gate-title-pass">✅ 验证通过 · 允许进入</p>'
                            f'<div class="gate-sub">匹配住户：<b>{r.name}</b> &nbsp;|&nbsp; '
                            f'宿舍房号：<b>{r.room}</b> &nbsp;|&nbsp; 学号：<b>{r.student_id}</b><br/>'
                            f'余弦相似度：<b>{primary["best_score"]:.4f}</b> （≥ 门禁阈值 τ = {threshold:.2f}）</div>'
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        near = primary.get("best_candidate")
                        near_txt = f"{near.name} ({near.room})" if near else "无"
                        st.markdown(
                            f'<div class="gate-deny">'
                            f'<p class="gate-title-deny">⛔ 验证未通过 · 拒绝进入（陌生访客拦截）</p>'
                            f'<div class="gate-sub">库内最接近住户：{near_txt} &nbsp;|&nbsp; '
                            f'最高余弦相似度：<b>{primary["best_score"]:.4f}</b> （&lt; 门禁阈值 τ = {threshold:.2f}）</div>'
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                    st.markdown(
                        f"""
                        <div style="display:flex; gap:10px; flex-wrap:wrap; margin:8px 0 12px 0;">
                          <div style="flex:1; min-width:110px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:8px 10px;">
                            <div style="font-size:0.78rem; color:#64748b;">检测 + 五点对齐</div>
                            <div style="font-size:1.15rem; font-weight:700; color:#0f172a;">{timing['detect_ms']:.1f} ms</div>
                          </div>
                          <div style="flex:1; min-width:110px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:8px 10px;">
                            <div style="font-size:0.78rem; color:#64748b;">特征向量提取</div>
                            <div style="font-size:1.15rem; font-weight:700; color:#0f172a;">{timing['embed_ms']:.1f} ms</div>
                          </div>
                          <div style="flex:1; min-width:110px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:8px 10px;">
                            <div style="font-size:0.78rem; color:#64748b;">住户库余弦检索</div>
                            <div style="font-size:1.15rem; font-weight:700; color:#0f172a;">{primary['match_ms']:.2f} ms</div>
                          </div>
                          <div style="flex:1; min-width:110px; background:#eff6ff; border:1px solid #bfdbfe; border-radius:8px; padding:8px 10px;">
                            <div style="font-size:0.78rem; color:#1d4ed8;">端到端总耗时</div>
                            <div style="font-size:1.15rem; font-weight:700; color:#1e3a8a;">{total_ms:.1f} ms</div>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    ic1, ic2, ic3 = st.columns([1.35, 0.9, 0.9], gap="small")
                    with ic1:
                        st.image(annotated, caption="原图检测框与五点定位", use_container_width=True)
                    with ic2:
                        st.image(faces[0].aligned, caption="五点对齐 (112×112)", use_container_width=True)
                    with ic3:
                        bc = primary.get("best_candidate")
                        if bc and os.path.exists(bc.avatar_path):
                            st.image(
                                bc.avatar_path,
                                caption=f"库内Top-1: {bc.name}",
                                use_container_width=True,
                            )

                    fig_bar = plot_topk_bar(primary["top_candidates"], threshold)
                    st.pyplot(fig_bar, use_container_width=True)
                    plt.close(fig_bar)

                    with st.expander("🔬 展开对比：全部已训练模型对当前抓拍人脸的识别结果"):
                        cmp_rows = []
                        for m_name in avail_models:
                            lm = get_cached_model(m_name)
                            t_a = pd.Timestamp.now()
                            q_e = lm.embed_one(faces[0].aligned, flip_tta=True)
                            el_ms = (pd.Timestamp.now() - t_a).total_seconds() * 1000.0
                            res_m = gallery.match(lm, q_e, lm.default_threshold, top_k=1)
                            bc_m = res_m.get("best_candidate")
                            cmp_rows.append(
                                {
                                    "模型方案": MODEL_LABELS.get(m_name, m_name),
                                    "Top-1 最相近住户": f"{bc_m.name} ({bc_m.room})" if bc_m else "-",
                                    "余弦相似度": round(res_m["best_score"], 4),
                                    "该模型标定阈值 τ": round(lm.default_threshold, 2),
                                    "门禁决策": "✅ 允许进入" if res_m["allowed"] else "⛔ 拒绝进入",
                                    "特征提取耗时(ms)": round(el_ms, 2),
                                }
                            )
                        st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

    # ===================== Tab 2: 住户模拟登记与名册 =====================
    with tab_enroll:
        ec1, ec2 = st.columns([1.05, 1.35], gap="large")
        with ec1:
            st.subheader("➕ 新增模拟宿舍住户登记")
            st.caption("无需重新训练模型：上传或拍摄 1~5 张人脸照片，系统自动完成五点对齐并存入多图平均特征原型。")
            r_name = st.text_input("住户姓名", placeholder="例如：张三")
            rc1, rc2 = st.columns(2)
            r_room = rc1.text_input("宿舍房号", value="北3栋-402")
            r_sid = rc2.text_input("学号 / 编号", value="20262088")

            enroll_mode = st.radio("登记照片来源", ["上传 1~5 张照片", "摄像头现场拍摄"], horizontal=True)
            raw_enroll_imgs: list[np.ndarray] = []
            if enroll_mode == "上传 1~5 张照片":
                files = st.file_uploader(
                    "选择同一住户的 1~5 张不同角度/表情清晰正面照",
                    type=["jpg", "jpeg", "png", "webp"],
                    accept_multiple_files=True,
                    key="enroll_uploader",
                )
                for f in (files or [])[:5]:
                    raw_enroll_imgs.append(np.array(Image.open(io.BytesIO(f.getvalue())).convert("RGB")))
            else:
                cam_e = st.camera_input("拍摄登记照片", key="enroll_cam")
                if cam_e is not None:
                    raw_enroll_imgs.append(np.array(Image.open(io.BytesIO(cam_e.getvalue())).convert("RGB")))

            aligned_list: list[np.ndarray] = []
            if raw_enroll_imgs:
                for im in raw_enroll_imgs:
                    fc = aligner.central_face(im)
                    if fc is not None:
                        aligned_list.append(fc)
                if aligned_list:
                    st.write(f"已成功检测并五点对齐 **{len(aligned_list)}/{len(raw_enroll_imgs)}** 张人脸：")
                    pcols = st.columns(min(5, len(aligned_list)))
                    for i, af in enumerate(aligned_list):
                        pcols[i % len(pcols)].image(af, caption=f"对齐 #{i + 1}", width=100)
                else:
                    st.warning("所选图片中未检测到有效人脸，请更换清晰正面照片。")

            if st.button("✅ 确认登记入库", type="primary", use_container_width=True):
                if not r_name.strip():
                    st.error("请填写住户姓名。")
                elif not aligned_list:
                    st.error("请至少提供 1 张可检测到人脸的照片。")
                else:
                    rid = gallery.enroll_resident(r_name, r_room, r_sid, aligned_list)
                    st.success(f"登记成功！住户【{r_name} ({r_room})】已入库（ID={rid}，共 {len(aligned_list)} 张对齐特征照）。")
                    st.rerun()

        with ec2:
            st.subheader(f"🏠 已登记模拟住户名册（共 {len(residents)} 人）")
            if not residents:
                st.info("当前住户库为空，可在左侧登记新住户，或点击侧边栏“重置并载入默认演示住户库”。")
            else:
                grid_cols = st.columns(3)
                for idx, res in enumerate(residents):
                    with grid_cols[idx % 3]:
                        with st.container(border=True):
                            if os.path.exists(res.avatar_path):
                                st.image(res.avatar_path, width=96)
                            st.markdown(f"**{res.name}**")
                            st.caption(f"房号：{res.room}  \n学号：{res.student_id}  \n底库：{res.num_photos} 张照片")
                            if st.button("移除", key=f"del_res_{res.resident_id}", use_container_width=True):
                                gallery.delete_resident(res.resident_id)
                                st.rerun()

    # ===================== Tab 3: 识别记录审计 =====================
    with tab_logs:
        st.subheader("📋 宿舍门禁历史通行记录")
        fc1, fc2, fc3 = st.columns([1.2, 1.0, 1.0])
        filt = fc1.selectbox("按门禁决策筛选", ["全部", "允许进入", "拒绝进入"])
        all_logs = gallery.get_logs(limit=300, decision_filter="全部")
        shown_logs = gallery.get_logs(limit=300, decision_filter=filt)

        n_total = len(all_logs)
        n_pass = sum(1 for r in all_logs if str(r["门禁决策"]).startswith("允许进入"))
        n_deny = sum(1 for r in all_logs if str(r["门禁决策"]).startswith("拒绝进入"))
        avg_ms = float(np.mean([r["总耗时(ms)"] for r in all_logs])) if all_logs else 0.0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("累计识别次数", f"{n_total} 次")
        k2.metric("允许通行次数", f"{n_pass} 次")
        k3.metric("陌生人拦截次数", f"{n_deny} 次")
        k4.metric("平均响应耗时", f"{avg_ms:.1f} ms")

        if shown_logs:
            df_logs = pd.DataFrame(shown_logs)
            st.dataframe(df_logs, use_container_width=True, hide_index=True)
            csv_bytes = df_logs.to_csv(index=False).encode("utf-8-sig")
            fc2.download_button("📥 导出记录 CSV", data=csv_bytes, file_name="access_logs.csv", mime="text/csv")
        else:
            st.info("暂无符合筛选条件的门禁通行记录。前往【门禁刷脸通行】标签页体验识别后将自动生成记录。")

        if fc3.button("🗑️ 清空全部记录"):
            gallery.clear_logs()
            st.session_state.pop("last_logged_key", None)
            st.rerun()

    # ===================== Tab 4: 对比实验与性能分析 =====================
    with tab_exp:
        st.subheader("📊 多模型对比实验结果与门禁阈值分析")
        sum_json = os.path.join(RESULTS_DIR, "metrics_summary.json")
        if not os.path.exists(sum_json):
            st.warning("尚未生成完整对比实验汇总文件，请运行 `python -m src.evaluate`。")
        else:
            with open(sum_json, encoding="utf-8") as fp:
                exp_data = json.load(fp)
            proto = exp_data.get("door_protocol", {})
            st.caption(
                f"评测基准：① LFW 标准 6,000 对 10 折人脸验证；② LFW 1:{proto.get('n_enrolled_residents', 40)} 开放集模拟宿舍门禁"
                f"（{proto.get('n_enrolled_residents', 40)} 位登记住户 × {proto.get('enroll_shots_per_resident', 3)} 张底库照，"
                f"{proto.get('n_resident_probes', 0)} 次住户刷脸 + {proto.get('n_stranger_probes', 0)} 次未登记陌生访客冲击；"
                "阈值全部在独立 CASIA 验证集上无泄漏标定）。"
            )

            pretty_rows = []
            for r in exp_data["models"]:
                pretty_rows.append(
                    {
                        "实验模型方案": r["title"],
                        "参数量(M)": r["params_M"],
                        "训练用时(min)": r["train_minutes"],
                        "LFW 10折准确率": f"{r['lfw_acc_10fold'] * 100:.2f}% ± {r['lfw_acc_std'] * 100:.2f}%",
                        "LFW ROC-AUC": f"{r['lfw_auc']:.4f}",
                        "LFW TAR@FAR=1%": f"{r['lfw_tar_far1'] * 100:.2f}%",
                        "门禁闭集Top-1": f"{r['door_closed_top1'] * 100:.2f}%",
                        "标定阈值 τ": f"{r['door_threshold']:.2f}",
                        "误识率 FAR": f"{r['door_far'] * 100:.2f}%",
                        "拒识率 FRR": f"{r['door_frr'] * 100:.2f}%",
                        "开放集综合准确率": f"{r['door_open_overall_acc'] * 100:.2f}%",
                        "单张总耗时(ms)": f"{r['total_ms']:.1f}",
                    }
                )
            st.dataframe(pd.DataFrame(pretty_rows), use_container_width=True, hide_index=True)

            g1, g2 = st.columns(2)
            p_bar = os.path.join(RESULTS_DIR, "model_bar_summary.png")
            p_roc = os.path.join(RESULTS_DIR, "roc_comparison.png")
            if os.path.exists(p_bar):
                g1.image(p_bar, caption="各组模型识别准确率与 CPU 推理耗时对比", use_container_width=True)
            if os.path.exists(p_roc):
                g2.image(p_roc, caption="LFW 标准 6000 对测试集 ROC 曲线对比", use_container_width=True)

            g3, g4 = st.columns(2)
            p_thr = os.path.join(RESULTS_DIR, "far_frr_threshold.png")
            p_trn = os.path.join(RESULTS_DIR, "training_curves.png")
            if os.path.exists(p_thr):
                g3.image(p_thr, caption="门禁阈值 FAR/FRR 权衡曲线与正负样本余弦相似度分布", use_container_width=True)
            if os.path.exists(p_trn):
                g4.image(p_trn, caption="深度模型训练损失与独立验证集 AUC 收敛过程", use_container_width=True)

            g5, g6 = st.columns(2)
            p_cm = os.path.join(RESULTS_DIR, "confusion_matrix_door.png")
            p_case = os.path.join(RESULTS_DIR, "case_analysis.png")
            if os.path.exists(p_cm):
                g5.image(p_cm, caption="模拟门禁开放集混淆矩阵（含陌生访客拒识）", use_container_width=True)
            if os.path.exists(p_case):
                g6.image(p_case, caption="典型成功识别/拒识与典型失败案例分析", use_container_width=True)

            p_eig = os.path.join(RESULTS_DIR, "eigenfaces_vis.png")
            if os.path.exists(p_eig):
                with st.expander("展开查看传统机器学习基线 M1 提取的特征脸 (Eigenfaces)"):
                    st.image(p_eig, width=720)


def SHORT_TAG(model_name: str) -> str:
    return {
        "m1_pca_lda": "M1:PCA+LDA",
        "m2_small_cnn_softmax": "M2:SmallCNN",
        "m3_shufflenet_arcface": "M3:ShuffleNet+Arc",
        "m4_resnet18_softmax": "M4:ResNet18+Soft",
        "m5_resnet18_arcface": "M5:ResNet18+Arc",
        "m6_resnet18_arcface_noaug": "M6:ResNet18-NoAug",
    }.get(model_name, model_name)


if __name__ == "__main__":
    main()
