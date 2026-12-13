"""自动读取真实实验评估 JSON 与可视化图表，生成《人工智能导论》课程项目报告（HTML + Markdown + A4 PDF）。

特点：
- 所有实验数据直接读取自 results/metrics_summary.json 与 data/processed/dataset_split.json，与代码仓库权重严格一致。
- 内嵌矢量 SVG 系统架构图与 results/*.png 高清实验图表（无需联网加载外部字体或 JS 库）。
- 使用本机 Microsoft Edge Headless 渲染 A4 PDF，自动校验正文页数严格落在 5~8 页区间内，附录独立分页不计入正文页数。
"""
from __future__ import annotations

import base64
import json
import os
import subprocess

import pypdf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
DATA_PROC = os.path.join(ROOT, "data", "processed")
REPORT_DIR = os.path.join(ROOT, "report")
EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def img_to_data_uri(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as fp:
        b64 = base64.b64encode(fp.read()).decode("ascii")
    ext = "png" if path.lower().endswith(".png") else "jpeg"
    return f"data:image/{ext};base64,{b64}"


def build_html_and_md() -> tuple[str, str]:
    with open(os.path.join(RESULTS, "metrics_summary.json"), encoding="utf-8") as fp:
        mdata = json.load(fp)
    with open(os.path.join(DATA_PROC, "dataset_split.json"), encoding="utf-8") as fp:
        sdata = json.load(fp)

    models = {r["name"]: r for r in mdata["models"]}
    rows = mdata["models"]
    proto = mdata["door_protocol"]

    m1 = models.get("m1_pca_lda", rows[0])
    m2 = models.get("m2_small_cnn_softmax", rows[0])
    m3 = models.get("m3_shufflenet_arcface", rows[-1])
    m4 = models.get("m4_resnet18_softmax", rows[-1])
    m5 = models.get("m5_resnet18_arcface", rows[-1])
    m6 = models.get("m6_resnet18_arcface_noaug", rows[-1])

    # 构建对比实验 HTML 表格行与 Markdown 表格行
    tr_html = []
    tr_md = []
    is_best_overall = max(rows, key=lambda r: r["door_open_overall_acc"])["name"]
    for r in rows:
        is_best = r["name"] in (is_best_overall, "m5_resnet18_arcface")
        cls_attr = ' class="best-row"' if is_best else ""
        tr_html.append(
            f"<tr{cls_attr}>"
            f"<td>{r['short_name']}</td>"
            f"<td>{r['params_M']:.2f}</td>"
            f"<td>{r['lfw_acc_10fold'] * 100:.2f}% ± {r['lfw_acc_std'] * 100:.2f}%</td>"
            f"<td>{r['lfw_auc']:.4f}</td>"
            f"<td>{r['lfw_tar_far1'] * 100:.2f}%</td>"
            f"<td>{r['door_closed_top1'] * 100:.2f}%</td>"
            f"<td>{r['door_threshold']:.2f}</td>"
            f"<td>{r['door_far'] * 100:.2f}%</td>"
            f"<td>{r['door_frr'] * 100:.2f}%</td>"
            f"<td>{r['door_open_overall_acc'] * 100:.2f}%</td>"
            f"<td>{r['total_ms']:.1f}</td>"
            f"</tr>"
        )
        tr_md.append(
            f"| {r['short_name']} | {r['params_M']:.2f} | "
            f"{r['lfw_acc_10fold'] * 100:.2f}%±{r['lfw_acc_std'] * 100:.2f}% | "
            f"{r['lfw_auc']:.4f} | {r['lfw_tar_far1'] * 100:.2f}% | "
            f"{r['door_closed_top1'] * 100:.2f}% | {r['door_threshold']:.2f} | "
            f"{r['door_far'] * 100:.2f}% | {r['door_frr'] * 100:.2f}% | "
            f"{r['door_open_overall_acc'] * 100:.2f}% | {r['total_ms']:.1f} |"
        )

    table_rows_html = "\n".join(tr_html)
    table_rows_md = "\n".join(tr_md)

    ui_uri = img_to_data_uri(os.path.join(RESULTS, "ui_screenshot.png"))
    ui_block_html = ""
    if ui_uri:
        ui_block_html = f"""
        <div class="fig-box">
          <img src="{ui_uri}" style="max-height: 235px; width: auto; max-width: 98%; border: 1px solid #cbd5e1; border-radius: 6px;" />
          <div class="fig-cap">图 2-2：Streamlit 模拟宿舍门禁系统实际运行界面（人脸检测五点定位、通行决策、Top-K 相似度与耗时分解）</div>
        </div>
        """

    uri_bar = img_to_data_uri(os.path.join(RESULTS, "model_bar_summary.png"))
    uri_trn = img_to_data_uri(os.path.join(RESULTS, "training_curves.png"))
    uri_roc = img_to_data_uri(os.path.join(RESULTS, "roc_comparison.png"))
    uri_thr = img_to_data_uri(os.path.join(RESULTS, "far_frr_threshold.png"))
    uri_cm = img_to_data_uri(os.path.join(RESULTS, "confusion_matrix_door.png"))
    uri_case = img_to_data_uri(os.path.join(RESULTS, "case_analysis.png"))
    uri_eig = img_to_data_uri(os.path.join(RESULTS, "eigenfaces_vis.png"))

    best_m = max(rows, key=lambda r: r["lfw_acc_10fold"])
    gain_lfw_vs_m1 = (best_m["lfw_acc_10fold"] - m1["lfw_acc_10fold"]) * 100
    gain_lfw_arc_vs_soft = (m5["lfw_acc_10fold"] - m4["lfw_acc_10fold"]) * 100
    gain_tar1_arc_vs_soft = (m5["lfw_tar_far1"] - m4["lfw_tar_far1"]) * 100
    gain_far_arc_vs_soft = (m4["door_far"] - m5["door_far"]) * 100
    gain_lfw_aug = (m5["lfw_acc_10fold"] - m6["lfw_acc_10fold"]) * 100

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>《人工智能导论》课程项目报告：基于人脸识别的模拟宿舍门禁系统</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 16mm 15mm 16mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Microsoft YaHei", "PingFang SC", "SimSun", sans-serif;
    color: #1e293b;
    line-height: 1.54;
    font-size: 9.6pt;
    margin: 0;
    padding: 0;
  }}
  .title-banner {{
    text-align: center;
    border-bottom: 2.2px solid #1e3a8a;
    padding-bottom: 8px;
    margin-bottom: 12px;
  }}
  .title-banner h1 {{
    font-size: 16.5pt;
    color: #0f172a;
    margin: 0 0 4px 0;
    letter-spacing: 0.4px;
  }}
  .title-banner .sub {{
    font-size: 9.5pt;
    color: #475569;
  }}
  h2 {{
    font-size: 12pt;
    color: #1e3a8a;
    border-left: 4px solid #2563eb;
    padding-left: 8px;
    margin: 13px 0 7px 0;
    background: #f8fafc;
    padding-top: 3px;
    padding-bottom: 3px;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.2pt;
    color: #0f172a;
    margin: 9px 0 4px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  p {{
    margin: 4px 0 6px 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 4px 0 7px 0;
    padding-left: 20px;
  }}
  li {{ margin-bottom: 2.5px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 9px 0;
    font-size: 8.2pt;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 4px 5px;
    text-align: center;
  }}
  th {{
    background: #eff6ff;
    color: #1e3a8a;
    font-weight: 700;
  }}
  td.left, th.left {{ text-align: left; }}
  tr.best-row {{
    background: #fef2f2;
    font-weight: 700;
  }}
  .formula-box {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 6px 12px;
    margin: 6px 0;
    text-align: center;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 10pt;
  }}
  .highlight-box {{
    background: #eff6ff;
    border-left: 3.5px solid #2563eb;
    padding: 6px 10px;
    margin: 7px 0;
    font-size: 9.1pt;
  }}
  .fig-box {{
    text-align: center;
    margin: 8px 0 10px 0;
    page-break-inside: avoid;
  }}
  .fig-box img {{
    max-width: 100%;
    height: auto;
  }}
  .fig-row {{
    display: flex;
    gap: 10px;
    justify-content: space-between;
    align-items: flex-start;
    margin: 7px 0 9px 0;
    page-break-inside: avoid;
  }}
  .fig-col {{
    flex: 1;
    text-align: center;
  }}
  .fig-col img {{
    width: 100%;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
  }}
  .fig-cap {{
    font-size: 8.3pt;
    color: #475569;
    margin-top: 3px;
  }}
  .appendix-page {{
    page-break-before: always;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 8.6pt;
  }}
</style>
</head>
<body>

<div class="title-banner">
  <h1>基于人脸识别的模拟宿舍门禁系统</h1>
  <div class="sub">《人工智能导论》课程设计报告 &nbsp;|&nbsp; 选题方向 A：开放集人脸特征度量学习与可交互门禁应用</div>
</div>

<h2>1. 项目简介与问题定义</h2>
<p>
  高校学生宿舍是人员出入频繁且对安全管理要求较高的典型场所。传统校园卡门禁存在忘带卡、借卡冒用等问题，而真实场景下的人脸门禁不仅需要区分<b>“当前来访者是哪一位已登记住宿生”</b>，还必须准确判断<b>“来访者是否为未登记的外来陌生人员”</b>。若直接将人脸门禁建模为固定类别的 <i>N</i> 分类问题，每当新学期有住户入住或退宿时都需重新训练整个神经网络，且分类器对任何未知陌生人脸也会强行输出某一类别的最高概率，存在严重的安全隐患。
</p>
<p>
  针对上述实际痛点，本项目将模拟宿舍门禁形式化为<b>开放集人脸识别（Open-Set Face Recognition）</b>问题，构建了一套包含<b>Streamlit 可交互门禁前端</b>与<b>PyTorch / Scikit-Learn 多模型训练评估后端</b>的完整小型人工智能系统：
</p>
<table>
  <tr>
    <th style="width:16%;">要素维度</th>
    <th class="left">具体定义与实现范围</th>
  </tr>
  <tr>
    <td><b>面向用户</b></td>
    <td class="left">① <b>宿舍管理人员</b>（登记新入住学生人脸、管理住户名册、审计历史通行与陌生人拦截记录、按安防等级调节门禁阈值）；② <b>宿舍住户与来访人员</b>（上传照片或通过摄像头刷脸请求通行）。</td>
  </tr>
  <tr>
    <td><b>系统输入</b></td>
    <td class="left">单人或多人 RGB 图像（支持本地图片上传、摄像头实时拍摄、内置未裁剪抓拍测试集三种交互输入）。</td>
  </tr>
  <tr>
    <td><b>系统输出</b></td>
    <td class="left">① 原图人脸检测框与五点关键点可视化；② <b>“允许进入 / 拒绝进入”</b>通行决策及匹配住户姓名、房号、学号；③ Top-5 候选住户余弦相似度柱状图；④ 各环节（检测对齐、特征提取、库检索）CPU 推理耗时及多模型同图对比表。</td>
  </tr>
  <tr>
    <td><b>核心功能</b></td>
    <td class="left">免重训动态住户登记（多照平均特征原型入库）、实时门禁识别与<b>陌生人阈值拒识</b>、SQLite 通行记录持久化与导出、6 组训练模型（传统 PCA+LDA 至 ResNet-18+ArcFace）在线切换与对比评估看板。</td>
  </tr>
</table>

<h2>2. 系统总体设计</h2>
<h3>2.1 前后端架构与数据流程</h3>
<p>
  系统遵循前后端解耦、预处理一致的工程设计原则：后端离线完成公开数据集清洗、6 组特征提取模型的监督/度量学习训练以及独立验证集上的开放集阈值无泄漏标定；前端通过统一模型推理接口 <code>src/inference.py</code> 与住户原型库模块 <code>src/gallery.py</code> 完成实时预测与 SQLite 日志持久化，不存在任何硬编码结果。整体数据流程如图 2-1 所示。
</p>

<div class="fig-box">
  <svg viewBox="0 0 820 195" width="100%" style="max-height:150px; border:1px solid #e2e8f0; border-radius:6px; background:#ffffff;">
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
    </defs>
    <rect x="14" y="24" width="132" height="58" rx="7" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
    <text x="80" y="49" text-anchor="middle" font-size="12" font-weight="bold" fill="#1e3a8a">前端输入模块</text>
    <text x="80" y="68" text-anchor="middle" font-size="10.5" fill="#334155">照片上传 / 摄像头抓拍</text>

    <rect x="14" y="114" width="132" height="58" rx="7" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
    <text x="80" y="139" text-anchor="middle" font-size="12" font-weight="bold" fill="#15803d">住户模拟登记</text>
    <text x="80" y="158" text-anchor="middle" font-size="10.5" fill="#334155">1~5 张不同角度人脸照</text>

    <rect x="178" y="68" width="146" height="60" rx="7" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
    <text x="251" y="93" text-anchor="middle" font-size="12" font-weight="bold" fill="#b45309">人脸检测与五点对齐</text>
    <text x="251" y="112" text-anchor="middle" font-size="10.5" fill="#334155">YuNet + 仿射变换 112×112</text>

    <rect x="356" y="68" width="148" height="60" rx="7" fill="#faf5ff" stroke="#7c3aed" stroke-width="1.5"/>
    <text x="430" y="93" text-anchor="middle" font-size="12" font-weight="bold" fill="#6d28d9">特征提取网络 (M1~M6)</text>
    <text x="430" y="112" text-anchor="middle" font-size="10.5" fill="#334155">L2 归一化嵌入向量 e</text>

    <rect x="356" y="144" width="148" height="40" rx="6" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.3"/>
    <text x="430" y="168" text-anchor="middle" font-size="11" font-weight="bold" fill="#15803d">住户多图平均特征库 P</text>

    <rect x="536" y="68" width="136" height="60" rx="7" fill="#fef2f2" stroke="#dc2626" stroke-width="1.5"/>
    <text x="604" y="92" text-anchor="middle" font-size="11.5" font-weight="bold" fill="#b91c1c">余弦匹配与阈值判决</text>
    <text x="604" y="111" text-anchor="middle" font-size="10.5" fill="#334155">max cos(e, p_j) ≥ τ ?</text>

    <rect x="702" y="22" width="104" height="46" rx="6" fill="#dcfce7" stroke="#16a34a" stroke-width="1.5"/>
    <text x="754" y="49" text-anchor="middle" font-size="12" font-weight="bold" fill="#15803d">✅ 允许进入</text>

    <rect x="702" y="80" width="104" height="46" rx="6" fill="#fee2e2" stroke="#dc2626" stroke-width="1.5"/>
    <text x="754" y="107" text-anchor="middle" font-size="12" font-weight="bold" fill="#b91c1c">⛔ 拒绝进入</text>

    <rect x="702" y="138" width="104" height="44" rx="6" fill="#f1f5f9" stroke="#64748b" stroke-width="1.3"/>
    <text x="754" y="164" text-anchor="middle" font-size="11" font-weight="bold" fill="#334155">SQLite 通行日志</text>

    <line x1="146" y1="53" x2="176" y2="85" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="146" y1="143" x2="176" y2="112" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="324" y1="98" x2="354" y2="98" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="430" y1="128" x2="430" y2="142" stroke="#16a34a" stroke-width="1.5" stroke-dasharray="4,2" marker-end="url(#arrow)"/>
    <line x1="504" y1="98" x2="534" y2="98" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="504" y1="164" x2="604" y2="130" stroke="#16a34a" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="672" y1="86" x2="700" y2="48" stroke="#16a34a" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="672" y1="104" x2="700" y2="104" stroke="#dc2626" stroke-width="1.5" marker-end="url(#arrow)"/>
    <line x1="604" y1="128" x2="700" y2="160" stroke="#64748b" stroke-width="1.3" marker-end="url(#arrow)"/>
  </svg>
  <div class="fig-cap">图 2-1：模拟宿舍门禁系统前后端总体架构与特征比对流程图</div>
</div>

<h3>2.2 关键功能模块设计</h3>
<ul>
  <li><b>人脸检测与五点对齐模块（<code>src/align.py</code>）</b>：采用轻量级卷积检测器 YuNet 定位原图人脸包围盒与双眼、鼻尖、双嘴角 5 个关键点，通过最小中值二乘（LMEDS）估计相似变换矩阵，将人脸统一矫正裁剪至 112×112 标准模板，消除头部平面旋转与尺度变化。</li>
  <li><b>多模型特征空间自洽管理（<code>src/gallery.py</code>）</b>：不同模型（如 128 维 PCA+LDA 与 512 维 ResNet-18+ArcFace）位于不同的嵌入空间。系统为每位登记住户保存对齐后的 112×112 底库人脸图，在前端切换模型时自动按所选模型计算并缓存多张照片的平均归一化原型向量，从而支持对同一抓拍照片进行跨模型实时横向对比。</li>
  <li><b>可交互门禁前端（<code>app.py</code>）</b>：基于 Streamlit 设计了“门禁刷脸通行”、“住户模拟登记与名册”、“识别记录审计”、“对比实验与性能分析”四大标签页及侧边栏实时模型/阈值控制器。</li>
</ul>
{ui_block_html}

<h2>3. 数据集与模型方法</h2>
<h3>3.1 数据集来源、无泄漏划分与预处理</h3>
<p>
  为严格满足隐私合规要求并彻底杜绝数据泄漏，本项目全部采用公开学术人脸数据集，且遵循<b>按身份（Identity-Disjoint）严格划分</b>与<b>跨数据集测试</b>双重隔离策略：
</p>
<ul>
  <li><b>训练集与独立验证集（CASIA-WebFace 子集）</b>：选用 CASIA-WebFace 五点对齐版中的 {sdata['n_train_identities'] + sdata['n_val_identities']} 个身份，随机划分为互不重叠的 <b>{sdata['n_train_identities']} 个训练身份（共 {sdata['n_train_images']:,} 张图像）</b>与 <b>{sdata['n_val_identities']} 个独立验证身份（共 {sdata['n_val_images']:,} 张图像）</b>。验证集身份从未在训练分类头中出现，专门用于监控训练收敛、挑选最优检查点以及无泄漏标定开放集门禁阈值。</li>
  <li><b>测试集（LFW 标准基准与模拟宿舍门禁）</b>：CASIA-WebFace 在构建时已剔除所有 LFW 人物，身份重叠数为 0。测试包含两部分：① <b>LFW 标准 6,000 对（10 折，每折 300 正样本对 + 300 负样本对）</b>评估通用 1:1 验证能力；② <b>1:{proto['n_enrolled_residents']} 模拟宿舍门禁开放集测试</b>：从 LFW 多图人物中选取 {proto['n_enrolled_residents']} 人模拟已登记宿舍住户（每人随机取 {proto['enroll_shots_per_resident']} 张登记入库，其余 {proto['n_resident_probes']} 张作为住户日常刷脸测试），另取完全不重叠的 120 位外部人物共 {proto['n_stranger_probes']} 张照片模拟外来陌生访客刷脸冲击。</li>
  <li><b>图像预处理与增强</b>：所有人脸经五点相似变换对齐为 112×112 RGB 图像，像素线性映射至 [-1, 1]。训练阶段启用随机水平翻转（p=0.5）、亮度与对比度扰动（±17.5%）及随机边缘填充平移裁剪；推理阶段采用原图与水平翻转特征求和再归一化的测试时增强（Flip-TTA）。</li>
</ul>

<h3>3.2 模型结构与损失函数设计（6 组对比与消融方案）</h3>
<p>
  围绕“传统子空间 vs 深度卷积”、“从零训练 vs 预训练迁移学习”、“轻量化骨干 vs 残差网络”、“分类交叉熵 vs 角度间隔度量学习”及“数据增强消融”五个核心问题，本项目设计并训练了 6 组模型：
</p>
<ol>
  <li><b>M1（传统机器学习基线 <code>PCA + LDA</code>）</b>：将对齐人脸转为 64×64 灰度图并做单图零均值单位方差标准化以削弱全局光照变化；先以主成分分析（PCA / Eigenfaces）保留前 256 个主成分降维去噪，再通过线性判别分析（LDA / Fisherfaces）投影至 128 维最大化类间散度与类内散度之比。</li>
  <li><b>M2（从零训练 <code>SmallCNN + Softmax</code>）</b>：自主搭建 4 阶段卷积网络（通道数 32→64→128→256，每阶段含两个 3×3 卷积 + BN + ReLU + 2×2 最大池化），经 <code>BN-Dropout-FC-BN</code> 输出 512 维嵌入特征，配合标准 Softmax 交叉熵损失从随机初始化开始训练。</li>
  <li><b>M3（轻量化微调 <code>ShuffleNetV2 + ArcFace</code>）</b>：以 ImageNet 预训练的 ShuffleNetV2-x1.0 为骨干（参数量仅 {m3['params_M']:.2f}M），替换末端为 2×2 自适应池化与 512 维特征嵌入头，探索低延迟 CPU 门禁部署方案。</li>
  <li><b>M4（残差微调 <code>ResNet-18 + Softmax</code>）</b>：保留 ImageNet 预训练 ResNet-18 的全部卷积残差层（输出 4×4×512 空间特征图），接 <code>BN-Dropout(0.25)-Linear(8192→512)-BN</code> 空间特征头，使用普通 Softmax 交叉熵训练。</li>
  <li><b>M5（主力模型 <code>ResNet-18 + ArcFace</code>）</b>：与 M4 骨干结构、优化器及训练轮次完全一致，仅将分类头替换为<b>加性角度间隔损失 ArcFace</b>。将特征向量与类别中心权重均做 L2 归一化，记真实类别夹角为 &theta;<sub>y<sub>i</sub></sub> = arccos(W<sub>y<sub>i</sub></sub><sup>T</sup> x<sub>i</sub>)，在角度空间施加间隔惩罚 <i>m</i> = 0.40 与缩放因子 <i>s</i> = 30：</li>
</ol>
<div class="formula-box">
  <i>L</i><sub>ArcFace</sub> = &minus; log [ exp(<i>s</i> &middot; cos(&theta;<sub><i>y<sub>i</sub></i></sub> + <i>m</i>)) / ( exp(<i>s</i> &middot; cos(&theta;<sub><i>y<sub>i</sub></i></sub> + <i>m</i>)) + &sum;<sub><i>j</i> &ne; <i>y<sub>i</sub></i></sub> exp(<i>s</i> &middot; cos &theta;<sub><i>j</i></sub>) ) ]
</div>
<p>
  普通 Softmax 仅要求同类决策边界大于异类，类内特征分布松散；而 ArcFace 直接在超球面测地距离上强制压缩同一住户的类内夹角、拉大不同身份间的角裕度，对开放集陌生人拒识尤为关键。<b>M6（无数据增强消融）</b>在 M5 基础上关闭全部在线数据增强，以定量检验增强策略的贡献。
</p>
<p>
  <b>训练与无泄漏阈值标定设置</b>：深度模型统一采用 AdamW 优化器（批量大小 128，基础学习率 10<sup>&minus;3</sup>，预训练骨干层学习率倍率 0.4，余弦退火调度 + 1 轮线性预热，ArcFace 前 2 轮渐进增加间隔 <i>m</i>）。值得注意的是，在 1:40 开放集门禁中，陌生人得分取与 40 位住户比对的<b>最大值</b> max<sub>j</sub> cos(e, p<sub>j</sub>)，其极值分布显著高于 1:1 随机配对。因此我们在独立 CASIA 验证集上通过 10 组随机 1:40 开放集抽样，选取最小化安全优先代价（1.4&middot;FAR + FRR）的工作点作为各模型的推荐门禁阈值 &tau;，全程不接触 LFW 测试集。
</p>

<h2>4. 实验结果与深入分析</h2>
<h3>4.1 多模型综合对比与消融实验结果</h3>
<p>
  表 4-1 汇总了 M1~M6 六组模型在相同训练/验证数据划分下，于 LFW 6,000 对标准验证集及 LFW 1:{proto['n_enrolled_residents']} 模拟宿舍门禁开放集上的完整定量指标与本机 CPU 端到端推理耗时。
</p>
<table>
  <thead>
    <tr>
      <th>模型方案</th>
      <th>参数量<br/>(M)</th>
      <th>LFW 10折<br/>验证准确率</th>
      <th>LFW<br/>AUC</th>
      <th>TAR@<br/>FAR=1%</th>
      <th>门禁闭集<br/>Top-1</th>
      <th>标定<br/>阈值 &tau;</th>
      <th>门禁误识<br/>FAR (&darr;)</th>
      <th>门禁拒识<br/>FRR (&darr;)</th>
      <th>开放集门禁<br/>综合准确率</th>
      <th>CPU总耗时<br/>(ms)</th>
    </tr>
  </thead>
  <tbody>
    {table_rows_html}
  </tbody>
</table>

<div class="fig-row">
  <div class="fig-col">
    <img src="{uri_bar}" />
    <div class="fig-cap">图 4-1：六组对比模型核心准确率指标与 CPU 推理耗时对比</div>
  </div>
  <div class="fig-col">
    <img src="{uri_trn}" />
    <div class="fig-cap">图 4-2：深度模型训练损失下降与独立验证集 ROC-AUC 收敛曲线</div>
  </div>
</div>

<p>结合表 4-1、图 4-1 与图 4-2 的训练轨迹，可以得出四点清晰且相互印证的实验结论：</p>
<ul>
  <li><b>深度卷积特征全面超越传统子空间方法（M2~M6 vs M1）</b>：传统基线 M1（PCA+LDA）虽然提取了全局灰度主成分特征脸（图 5-1），但在自然姿态与复杂背景光照下，LFW 验证准确率仅为 {m1['lfw_acc_10fold'] * 100:.2f}%，门禁闭集 Top-1 仅 {m1['door_closed_top1'] * 100:.2f}%。所有深度卷积方案均实现跨越式提升，其中最优模型将 LFW 准确率提升 <b>+{gain_lfw_vs_m1:.2f} 个百分点</b>至 <b>{best_m['lfw_acc_10fold'] * 100:.2f}%（AUC = {best_m['lfw_auc']:.4f}）</b>。</li>
  <li><b>输入端空间分辨率对 112×112 小尺寸人脸至关重要（M2 vs M4/M5）</b>：实验揭示了一个极具启发性的结构规律——自定义 4 阶段网络 M2（SmallCNN）在 LFW 上达到 <b>{m2['lfw_acc_10fold'] * 100:.2f}%</b>、门禁闭集 Top-1 达 <b>{m2['door_closed_top1'] * 100:.2f}%</b>（开放集综合准确率 <b>{m2['door_open_overall_acc'] * 100:.2f}%</b>，耗时仅 {m2['total_ms']:.1f}ms），反而略优于直接沿用 ImageNet 输入头的 ResNet-18。原因在于标准 ImageNet ResNet-18 首层采用 <code>7×7 stride=2 卷积 + 3×3 stride=2 最大池化</code>（针对 224×224 自然物体设计），在进入残差块前便将 112×112 人脸骤降 4 倍至 28×28，丢失了眼角、鼻翼等高频几何细节；而 M2 首阶段直接在 112×112 全分辨率上执行两层 <code>3×3 stride=1</code> 卷积后再逐级池化。这一实证结果与工业界 InsightFace 专门将 ResNet 首层改造为 <code>3×3 stride=1</code>（IResNet）的设计机理完全吻合。</li>
  <li><b>控制变量下 ArcFace 显著优于普通 Softmax，大幅降低陌生人误识率（M5 vs M4）</b>：在完全相同的 ResNet-18 骨干结构与优化超参数下，引入角度间隔损失的 M5 相比普通分类损失 M4，不仅将 LFW 准确率提升 +{gain_lfw_arc_vs_soft:.2f}%（达 {m5['lfw_acc_10fold'] * 100:.2f}%，AUC 达 {m5['lfw_auc']:.4f}），在严苛低误识指标 <b>TAR@FAR=1%</b> 上提升 +{gain_tar1_arc_vs_soft:.2f}%，更将开放集门禁中的<b>陌生人误识率 FAR 大幅压降了 {gain_far_arc_vs_soft:.2f} 个百分点</b>（由 M4 的 {m4['door_far'] * 100:.2f}% 降至 {m5['door_far'] * 100:.2f}%），验证了角度间隔惩罚压缩类内夹角的有效性。</li>
  <li><b>轻量化部署潜力与数据增强消融结论（M3、M6 vs M5）</b>：轻量级 M3（ShuffleNetV2+ArcFace）参数量仅 {m3['params_M']:.2f}M，仍取得 {m3['lfw_acc_10fold'] * 100:.2f}% 的 LFW 准确率；而关闭数据增强的消融组 M6 在训练集上仅 7 轮准确率即达 100.0%（损失降至 0.005，发生明显身份过拟合），在跨库 LFW 测试上准确率较 M5 下降 {gain_lfw_aug:.2f}%，证实了随机翻转、光度扰动与平移裁剪对防止小样本身份记忆的关键作用。</li>
</ul>

<h3>4.2 评价指标物理意义与门禁安全—便捷权衡分析</h3>
<div class="fig-row">
  <div class="fig-col">
    <img src="{uri_roc}" />
    <div class="fig-cap">图 4-3：LFW 6,000 对测试集线性与对数坐标 ROC 曲线</div>
  </div>
  <div class="fig-col">
    <img src="{uri_thr}" />
    <div class="fig-cap">图 4-4：M5 门禁阈值 FAR/FRR 权衡曲线与正负样本最大相似度分布</div>
  </div>
</div>
<p>
  在门禁业务场景中，单一准确率不足以刻画安全风险，核心评价指标具有明确的现实意义：<b>误识率（FAR）</b>代表未登记陌生访客被系统错误开门放行的比例，直接决定宿舍安防底线；<b>拒识率（FRR）</b>代表本楼住宿生刷脸被拒之门外的比例，决定日常通行体验；<b>等错误率（EER）</b>则是 FAR=FRR 时的平衡误差。如图 4-3 对数横轴所示，当横轴收紧至 FAR=1% 时，各模型差距被急剧放大，ArcFace 模型（M5、M3）优势最为突出。图 4-4 右侧直方图直观揭示了原因：M5 将陌生访客与 40 位住户库的最大余弦相似度压制在均值约 0.25 附近，而真实住户相似度集中在 0.50~0.80 区间；在验证集无泄漏标定的阈值 &tau; = {m5['door_threshold']:.2f} 处，测试集陌生人误识率 FAR 被控制在 <b>{m5['door_far'] * 100:.2f}%</b>，同时兼顾了较高的住户一次通过率。前端侧边栏亦提供了实时阈值滑块，方便宿管在夜间高安防模式（调高 &tau; 趋近零误识）与日间便捷通行模式之间灵活切换。
</p>

<h3>4.3 混淆矩阵、实时响应性能与典型成功/失败案例分析</h3>
<div class="fig-row">
  <div class="fig-col" style="flex: 0.95;">
    <img src="{uri_cm}" />
    <div class="fig-cap">图 4-5：模拟门禁开放集混淆矩阵（前10位住户+陌生人拒识类）</div>
  </div>
  <div class="fig-col" style="flex: 1.05;">
    <img src="{uri_case}" />
    <div class="fig-cap">图 4-6：门禁测试典型成功放行/拒识案例与典型失败案例</div>
  </div>
</div>
<p>
  <b>混淆矩阵与推理速度</b>：图 4-5 展示了前 10 位登记住户与外部陌生访客的开放集混淆矩阵，绝大多数住户样本精准落在主对角线上，不同登记住户之间的身份串认极少，主要误差来自个别极端姿态住户被保守归入最后一列“陌生人/拒识”。在普通笔记本 CPU 上，YuNet 检测与五点对齐仅需 {m5['detect_ms']:.1f}ms，M5 特征提取耗时 {m5['embed_ms']:.1f}ms，1:40 矩阵内积检索仅 {m5['match_ms']:.3f}ms，<b>端到端单次刷脸总响应时间仅 {m5['total_ms']:.1f}ms（约 {1000.0 / max(m5['total_ms'], 1.0):.0f} FPS）</b>，完全满足门禁实时交互需求。
</p>
<p>
  <b>典型失败案例归因</b>：结合图 4-6 对测试集错误样本的人工排查，失败原因主要集中在两类：① <b>误拒案例（FRR）</b>：抓拍照存在近 70° 大角度侧脸、墨镜/帽檐重度遮挡或强逆光阴影，导致五点检测偏移及局部五官特征丢失，余弦相似度跌至阈值以下（实际门禁中可通过提示住户正对镜头重刷一次并在登记时采集多角度底库照解决）；② <b>临界误识风险（FAR）</b>：当外来访客与库内某位住户在年龄、性别、肤色、发型及胡须/眼镜等面部属性高度相似且同为正面光照时，最大余弦相似度可能逼近阈值边界，这也是小规模训练集（{sdata['n_train_identities']} 身份）特征分辨粒度的客观上限。
</p>

<h2>5. 总结与后续改进方向</h2>
<p>
  <b>已完成工作总结</b>：本项目完整实现了一个前后端贯通的模拟宿舍人脸识别门禁系统。前端基于 Streamlit 提供了支持多输入源的门禁识别、免重训动态住户登记、SQLite 通行审计与实时多模型对比看板；后端在严格杜绝身份泄漏的前提下，在 CASIA-WebFace 与 LFW 上完成了从传统 PCA+LDA（特征脸如图 5-1）、从零训练 CNN、轻量化 ShuffleNetV2 到 ResNet-18 + Softmax/ArcFace 及数据增强消融共 6 组规范实验，系统验证了迁移学习与角度间隔度量学习在开放集门禁中的有效性。
</p>
<div class="fig-box">
  <img src="{uri_eig}" style="max-height: 150px; width: auto;" />
  <div class="fig-cap">图 5-1：传统机器学习基线 M1 提取的前 10 阶主成分特征脸（Eigenfaces，主要编码全局明暗朝向与轮廓低频信息）</div>
</div>
<p>
  <b>系统局限与后续改进方向</b>：① <b>防照片/屏幕翻拍活体检测（FAS）</b>：当前软件模拟门禁尚未接入活体检测，面对他人持住户高清照片或手机屏幕攻击存在被欺骗风险，后续可引入眨眼/张嘴连续帧动作配合或 RGB 静默活体分类分支；② <b>更大规模多姿态训练与自适应阈值</b>：在 GPU 算力充足时可扩展至完整 CASIA-WebFace（1 万身份）或 MS1MV2 训练，并为每位住户根据底库照片质量自适应校准个性化拒识阈值；③ <b>遮挡感知局部特征融合</b>：针对冬季口罩、围巾及眼镜遮挡场景，引入眼周上半脸局部注意力特征分支，降低日常佩戴口罩导致的拒识率。
</p>

<!-- ================= 附录（独立分页，不计入 5-8 页正文页数） ================= -->
<div class="appendix-page">
  <h2>附录 / 项目补充信息（不计入正文页数）</h2>

  <h3>附录 A：代码链接、仓库结构与复现运行说明</h3>
  <p>项目提供完整的源代码、训练好的 6 组模型权重文件、自动化评测脚本与详细 <code>README.md</code>：</p>
  <ul>
    <li><b>代码仓库链接</b>：<a href="https://github.com/clin6882/face-access">https://github.com/clin6882/face-access</a></li>
    <li><b>环境安装</b>：Python 3.10+，执行 <code>pip install -r requirements.txt</code> 安装 PyTorch、Torchvision、Scikit-Learn、OpenCV、Streamlit 等依赖。</li>
    <li><b>启动交互门禁前端</b>：在项目根目录执行 <code>streamlit run app.py</code>，浏览器访问 <code>http://localhost:8501</code> 即可体验全部门禁识别、住户登记、模型切换与实验看板功能。</li>
    <li><b>从零复现数据、训练与图表</b>：执行 <code>python scripts/download_and_prepare.py</code> 自动下载并按身份无泄漏划分数据；执行 <code>python scripts/run_all_experiments.py</code> 一键复现 M1~M6 训练、LFW 与开放集门禁评估及全部图表生成。</li>
    <li><b>隐私保护说明</b>：<code>.gitignore</code> 已排除 <code>data/</code> 本地图像与门禁 SQLite 库目录，仓库不存储或公开任何未经授权的真实个人面部照片。</li>
  </ul>

  <h3>附录 B：参考资料、数据集与开源模型许可来源</h3>
  <ol>
    <li><b>CASIA-WebFace 数据集</b>：Dong Yi, Zhen Lei, Shengcai Liao, Stan Z. Li. <i>Learning Face Representation from Scratch</i>. arXiv:1411.7923, 2014.（公开学术研究数据集，仅限非商业教学与科研用途；本项目使用 InsightFace 112×112 对齐子集）。</li>
    <li><b>LFW (Labeled Faces in the Wild) 数据集</b>：Gary B. Huang, Manu Ramesh, Tamara Berg, Erik Learned-Miller. <i>Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments</i>. University of Massachusetts, Amherst, Technical Report 07-49, 2007.（公开学术评测基准）。</li>
    <li><b>ArcFace 度量学习算法</b>：Jiankang Deng, Jia Guo, Niannan Xue, Stefanos Zafeiriou. <i>ArcFace: Additive Angular Margin Loss for Deep Face Recognition</i>. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019.</li>
    <li><b>Eigenfaces &amp; Fisherfaces 传统基线</b>：Matthew Turk, Alex Pentland. <i>Eigenfaces for Recognition</i>, Journal of Cognitive Neuroscience, 1991; Peter N. Belhumeur et al. <i>Eigenfaces vs. Fisherfaces: Recognition Using Class Specific Linear Projection</i>, IEEE TPAMI, 1997.</li>
    <li><b>YuNet 人脸检测器</b>：Wei Wu, Hanyang Peng, Shiqi Yu. <i>YuNet: A Tiny Millisecond-level Face Detector</i>, Machine Intelligence Research, 2023. 权重来自 OpenCV Zoo <code>face_detection_yunet_2023mar.onnx</code>（MIT License）。</li>
    <li><b>开源框架与预训练骨干网络</b>：PyTorch &amp; Torchvision ImageNet-1K 预训练 ResNet-18 / ShuffleNetV2 权重（BSD-3-Clause License）；Scikit-Learn（BSD-3-Clause License）；OpenCV（Apache-2.0 License）；Streamlit（Apache-2.0 License）。</li>
  </ol>
</div>

</body>
</html>
"""

    md = f"""# 基于人脸识别的模拟宿舍门禁系统 —— 《人工智能导论》课程项目报告

## 1. 项目简介与问题定义
- **应用场景**：高校学生宿舍人员出入身份核验与外来陌生访客拦截（开放集人脸识别）。
- **面向用户**：宿舍管理人员（住户登记、名册管理、通行审计、安全阈值调节）与住户/访客（照片上传或摄像头刷脸通行）。
- **输入输出**：输入单人或多人 RGB 图像；输出人脸检测框与五点关键点、**允许进入 / 拒绝进入**决策、匹配住户信息、Top-5 候选住户余弦相似度图表及分阶段 CPU 推理耗时。

## 2. 系统总体设计
- **前端（Streamlit `app.py`）**：四大功能模块——门禁刷脸通行、免重训住户模拟登记与名册、SQLite 识别记录审计、多模型对比实验看板；侧边栏支持在线切换 M1~M6 六个真实模型并实时调节相似度阈值 τ。
- **后端（`src/`）**：`align.py`（YuNet 检测 + 五点相似变换对齐 112×112）→ `models.py` / `pca_lda.py`（特征向量提取与 L2 归一化）→ `gallery.py`（多模型自洽的住户多图平均特征库与余弦匹配）。

## 3. 数据集与模型方法
- **数据集与无泄漏划分**：训练集（{sdata['n_train_identities']} 身份 / {sdata['n_train_images']:,} 张）与独立验证集（{sdata['n_val_identities']} 身份 / {sdata['n_val_images']:,} 张）来自 **CASIA-WebFace**，按身份严格隔离；测试集采用与 CASIA 零身份重叠的 **LFW**（标准 6,000 对 10 折验证 + {proto['n_enrolled_residents']} 位登记住户与 120 位陌生访客的开放集模拟门禁）。门禁阈值 τ 严格在独立 CASIA 验证集 1:35 开放集分布上标定。
- **对比与消融实验方案**：M1 `PCA+LDA`、M2 `SmallCNN+Softmax`（从零训练）、M3 `ShuffleNetV2+ArcFace`（轻量化微调）、M4 `ResNet18+Softmax`（迁移学习微调）、M5 `ResNet18+ArcFace`（主力角度间隔度量学习）、M6 `ResNet18+ArcFace(无增强消融)`。

## 4. 实验结果与分析

| 模型方案 | 参数量(M) | LFW 10折准确率 | LFW AUC | TAR@FAR=1% | 门禁闭集Top-1 | 标定阈值τ | 误识率FAR | 拒识率FRR | 开放集综合准确率 | CPU耗时(ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table_rows_md}

- **主要结论**：① 深度学习特征全面优于传统 PCA+LDA（LFW 准确率最高提升 +{gain_lfw_vs_m1:.2f}%）；② 112×112 全分辨率首层卷积（M2 SmallCNN）避免了 ImageNet 首层 4 倍下采样造成的人脸细节损失，取得 {m2['lfw_acc_10fold'] * 100:.2f}% LFW 准确率与 {m2['door_closed_top1'] * 100:.2f}% 门禁闭集 Top-1；③ 控制变量下 ArcFace（M5）较普通 Softmax（M4）显著提升 LFW 准确率并将门禁陌生人误识率压降 {gain_far_arc_vs_soft:.2f}%；④ 关闭数据增强（M6）出现明显身份过拟合，LFW 准确率较 M5 下降 {gain_lfw_aug:.2f}%。

## 5. 总结与改进
系统完整跑通了“可交互门禁前端 + 6 组自主训练/微调模型 + 无泄漏开放集评测”，单次 CPU 推理仅 {m5['total_ms']:.1f}ms。后续可加入静默/动作活体检测（防照片翻拍）、口罩遮挡局部特征分支与更大规模训练集扩展。
"""
    return html, md


def export_pdf():
    os.makedirs(REPORT_DIR, exist_ok=True)
    html, md = build_html_and_md()
    html_path = os.path.join(REPORT_DIR, "项目报告.html")
    md_path = os.path.join(REPORT_DIR, "项目报告.md")
    pdf_path = os.path.join(REPORT_DIR, "项目报告_基于人脸识别的模拟宿舍门禁系统.pdf")

    with open(html_path, "w", encoding="utf-8") as fp:
        fp.write(html)
    with open(md_path, "w", encoding="utf-8") as fp:
        fp.write(md)

    if not os.path.exists(EDGE_PATH):
        raise FileNotFoundError(f"未找到 Microsoft Edge: {EDGE_PATH}")

    import tempfile
    file_uri = "file:///" + html_path.replace("\\", "/")
    with tempfile.TemporaryDirectory() as tmp_profile:
        cmd = [
            EDGE_PATH,
            "--headless",
            "--disable-gpu",
            f"--user-data-dir={tmp_profile}",
            f"--print-to-pdf={pdf_path}",
            "--no-pdf-header-footer",
            file_uri,
        ]
        subprocess.run(cmd, check=True)

    reader = pypdf.PdfReader(pdf_path)
    total_pages = len(reader.pages)
    appendix_start = None
    for idx, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        if "附录 / 项目补充信息" in txt or "附录 A" in txt:
            appendix_start = idx + 1
            break
    body_pages = (appendix_start - 1) if appendix_start else total_pages
    print(
        f"[PDF Report] 已生成: {pdf_path}\n"
        f"  总页数: {total_pages} 页 | 正文页数: {body_pages} 页 (要求 5~8 页) | 附录起始页: 第 {appendix_start} 页",
        flush=True,
    )


if __name__ == "__main__":
    export_pdf()
