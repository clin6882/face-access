# 基于人脸识别的模拟宿舍门禁系统（Face-Access）

《人工智能导论》课程大作业项目 —— **方向 A：基于人脸识别的模拟宿舍门禁系统**。

本项目实现了一套**前后端连通、模型自主训练/微调、严格无泄漏评估并支持开放集陌生人拒识**的软件模拟门禁系统。系统采用**“人脸检测与五点相似变换对齐 → 特征向量提取（Embedding） → 住户原型库余弦相似度匹配 + 阈值拒识”**架构：新住户登记时只需采集 1~5 张照片提取平均特征向量入库，无需重新训练网络；门禁识别时既能识别已登记住户身份，又能通过标定阈值有效拦截未登记陌生访客。

---

## 一、主要功能与技术亮点

1. **完整的前端可交互界面（Streamlit）**
   - **门禁刷脸通行**：支持**一键测试样本库**（含住户未入库新抓拍照与外部陌生访客照）、**本地单人/多人照片上传**以及**摄像头实时抓拍**三种输入方式；实时展示检测框、五点关键点、对齐后人脸、**允许进入 / 拒绝进入**决策卡片、Top-5 候选住户余弦相似度柱状图、分阶段推理耗时，以及**全部 6 个已训练模型同图横向对比**。
   - **住户模拟登记与名册管理**：支持输入姓名、宿舍房号、学号并上传/抓拍 1~5 张照片实时对齐入库，支持名册浏览、单人移除与一键重置默认演示库。
   - **通行记录审计**：基于 SQLite 持久化记录每次识别的时间、来源、模型、阈值、决策、匹配房号、相似度及耗时，支持筛选、统计与 CSV 导出。
   - **模型切换与对比实验看板**：支持在侧边栏实时切换 6 个训练模型并动态调节门禁阈值 $\tau$，内置全套实验指标汇总表与高分辨率评估图表。

2. **扎实的机器学习/深度学习对比与消融实验（共 6 组）**
   - **M1（传统机器学习基线）**：`PCA (Eigenfaces) + LDA (Fisherfaces)` 子空间投影 + 余弦匹配。
   - **M2（从零训练轻量 CNN）**：自定义 4 阶段双卷积块 `SmallCNN` + `Softmax` 交叉熵损失。
   - **M3（轻量化骨干微调 + 度量学习）**：`ShuffleNetV2-x1.0` 预训练微调 + `ArcFace` 加性角度间隔损失。
   - **M4（残差网络迁移学习 + 分类损失）**：`ResNet-18` ImageNet 预训练微调 + `Softmax` 交叉熵损失。
   - **M5（主力模型：残差网络微调 + 度量学习）**：`ResNet-18` 预训练微调 + `ArcFace` ($s=30, m=0.40$)。
   - **M6（数据增强消融实验）**：`ResNet-18 + ArcFace` 关闭随机翻转/光度抖动/平移裁剪增强。

3. **严谨的无数据泄漏划分与双维度评估**
   - **跨库零身份重叠**：训练与验证集来自 **CASIA-WebFace**（260 个训练身份 + 60 个独立验证身份，按身份严格划分）；最终验证基准与模拟宿舍门禁测试来自 **LFW**（CASIA-WebFace 构建时已剔除全部 LFW 人物）。
   - **开放集阈值无泄漏标定**：门禁判决阈值 $\tau$ 严格在 CASIA 独立验证集的 `1:40` 开放集分布上标定（无需触碰 LFW 测试集），再迁移至 LFW 模拟门禁（40 位登记住户 + 120 位未登记外来陌生人）评估闭集 Top-1 准确率、误识率（FAR）、拒识率（FRR）及端到端 CPU 推理延迟。

---

## 二、目录结构

```text
face-access/
├── app.py                          # Streamlit 可交互门禁前端主程序
├── requirements.txt                # Python 环境依赖声明
├── configs/                        # 深度学习对比与消融实验 YAML 配置
│   ├── m2_small_cnn_softmax.yaml
│   ├── m3_shufflenet_arcface.yaml
│   ├── m4_resnet18_softmax.yaml
│   ├── m5_resnet18_arcface.yaml
│   └── m6_resnet18_arcface_noaug.yaml
├── src/                            # 后端核心模块
│   ├── align.py                    # YuNet 人脸检测与五点仿射对齐 (112x112)
│   ├── models.py                   # SmallCNN / ShuffleNetV2 / ResNet-18 与 Softmax / ArcFace 头
│   ├── pca_lda.py                  # M1 传统机器学习 Eigenfaces(PCA)+Fisherfaces(LDA) 训练与推理
│   ├── train.py                    # 深度模型统一训练、学习率调度与验证集监控脚本
│   ├── metrics.py                  # 1:1 验证指标、10 折交叉验证与正负样本对采样
│   ├── inference.py                # 统一模型加载注册表、耗时统计与中文检测框绘制
│   ├── gallery.py                  # 模拟宿舍住户多模型原型缓存与 SQLite 通行记录管理
│   └── evaluate.py                 # LFW 6000对评测 + 1:40 开放集门禁评测 + 全套图表生成
├── scripts/                        # 自动化数据、实验与报告脚本
│   ├── fast_download.py            # 多线程 HTTP Range 断点下载器
│   ├── download_and_prepare.py     # 一键下载并构建 CASIA-WebFace 子集与 LFW 测试集
│   ├── seed_demo.py                # 初始化默认演示住户特征库与未裁剪测试样本集
│   ├── run_all_experiments.py      # 一键复现全部训练、评测与数据库初始化
│   └── build_report_pdf.py         # 自动汇总实验数据与图表并导出 PDF 课程报告
├── weights/                        # YuNet 人脸检测 ONNX 模型权重
├── checkpoints/                    # 训练保存的 M1~M6 模型权重与训练日志
├── results/                        # 对比实验汇总 JSON/CSV 及高分辨率可视化图表
└── report/                         # 课程项目报告（PDF / Markdown）与演示视频讲稿
```

---

## 三、环境安装与快速复现

### 1. 安装依赖

建议使用 Python 3.10+：

```bash
pip install -r requirements.txt
```

### 2. 直接启动可交互门禁系统（已附训练好的模型权重时）

```bash
streamlit run app.py
```

浏览器打开 `http://localhost:8501` 即可交互体验住户刷脸放行、陌生人拒识、现场住户登记、模型切换与阈值分析。

### 3. 从零完整复现数据准备、6 组模型训练与评估

```bash
# 第一步：自动下载公开数据集（CASIA-WebFace 子集 + LFW）与 YuNet 检测器并完成预处理
python scripts/download_and_prepare.py

# 第二步：依次训练 M1~M6 共 6 组模型、执行 LFW 1:1 与 1:40 开放集门禁评估并初始化演示库
python scripts/run_all_experiments.py
```

也可以单独训练或评测某一组实验：

```bash
python -m src.pca_lda --name m1_pca_lda
python -m src.train --config configs/m5_resnet18_arcface.yaml
python -m src.evaluate
```

---

## 四、数据来源、合规与开源许可说明

本项目严格遵守隐私与数据合规要求，**仅使用公开学术研究数据集**，未采集、上传或公开任何未经授权的他人人脸数据；代码仓库中亦不提交任何个人隐私照片（`data/` 已列入 `.gitignore`）：

- **CASIA-WebFace**：Yi et al., *Learning Face Representation from Scratch*, arXiv:1411.7923, 2014（仅限非商业学术研究与教学用途）。
- **LFW (Labeled Faces in the Wild)**：Huang et al., *Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments*, UMass Amherst Technical Report 07-49, 2007（学术研究公开基准）。
- **YuNet 人脸检测模型**：OpenCV Zoo `face_detection_yunet_2023mar.onnx`（MIT License）。
- **深度学习与科学计算框架**：PyTorch / Torchvision（BSD-3-Clause）、Scikit-Learn（BSD-3-Clause）、OpenCV（Apache-2.0）、Streamlit（Apache-2.0）。
