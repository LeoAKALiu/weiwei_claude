# 视频中去除脚手架绿色防护网并保留脚手架结构的多帧开源方案调研

## 执行摘要

从可执行性看，最稳妥的方案不是寻找一个“现成 end-to-end 仓库”，而是采用**混合流水线**：先做多帧配准，再做绿网置信图与 alpha 分离，再做脚手架线结构保护，随后进行跨帧鲁棒融合，最后用单帧或视频 inpainting 只修补剩余空洞。原因很直接：我没有检索到专门针对“绿色施工防护网去除且保留脚手架杆件”的完整官方开源 pipeline；最接近的是多帧 de-fencing 论文与数据集，而真正可落地的开源能力分散在多个仓库中。优先可复用的底座建议围绕 entity["company","GitHub","code hosting platform"] 官方仓库，基于 entity["organization","OpenCV","computer vision library"]、entity["organization","Kornia","computer vision library"] 和 entity["organization","PyTorch","deep learning framework"] 组织：小位移/近乎平面场景用 ORB/ECC/单应即可，低纹理或大位移优先 LoFTR，绿网分离优先 PyMatting 与 GCA/FBA，杆件保护优先 LSD/Hough，修复先 LaMa，存在明显时序闪烁时再用 E2FGVI 或 STTN。citeturn40view0turn21search4turn14view0turn14view3turn16view4turn14view6turn40view3turn14view11turn14view12turn14view13turn30view0turn13view0

## 关键推荐清单

| 优先级 | 资源 | 覆盖维度 | 在本任务中的角色 | 许可证 | 预训练/示例 | 关键路径/脚本 | 工程难度 | 时间估计 |
|---|---|---|---|---|---|---|---|---|
| 高 | OpenCVciteturn40view0turn21search4turn20search1turn40view3turn42search5 | 1/5 | ORB、单应、ECC、光流、LSD/Hough 的通用底座 | 现代 4.x/5.x 为 Apache 2.0 | 官方教程充足；无预训练依赖 | `findHomography`、`findTransformECC`、`calcOpticalFlow*`、`LineSegmentDetector.detect` | 低 | MVP 1–2 天 |
| 高 | LoFTR + Korniaciteturn14view0turn16view0turn31view2turn24view6turn22search4 | 1 | 低纹理立面、大位移匹配；给 homography 或局部 warp 提供高质量对应点 | Apache 2.0 / Apache 2.0 | 有教程、Colab、repo demo | `demo/run_demo.sh`、`demo_loftr.py`、`kornia.feature.LoFTR` | 中 | MVP 0.5–1 天 |
| 高 | PyMattingciteturn14view3turn31view0turn31view1turn24view7turn23search5 | 3/4 | closed-form、KNN matting 与 foreground estimation；很适合做“绿网 alpha + 去绿污染”基线 | MIT | 示例完整 | `cutout()`、`estimate_foreground_ml()` | 低 | MVP 0.5–1 天 |
| 高 | GCA-Mattingciteturn24view9turn16view4turn25view2turn22search10 | 3 | 高质量 trimap-based alpha matte；适合细网丝与半透明边缘 | 代码 MIT；Adobe 预训练权重非商用 | 有 checkpoint 与 demo | `demo.py`、`config/*.toml`、`checkpoints/gca-dist-all-data` | 中 | 原型 1–2 天 |
| 高 | FBA_Mattingciteturn14view6turn16view5turn24view8turn22search3 | 3/4 | 同时预测前景、背景、alpha；对“去绿污染/去边缘串色”尤其有价值 | MIT | 有 demo、notebook、HuggingFace | `demo.py`、`FBA Matting.ipynb` | 中 | 原型 1–2 天 |
| 中高 | HAWP / SOLD2 / OpenCV LSD-Houghciteturn14view9turn14view10turn24view0turn24view1turn40view3turn6search7 | 5 | 检测杆件线结构并生成 protection mask；避免融合/修补把脚手架“抹掉” | MIT / MIT / Apache 2.0 | HAWP 有下载脚本；OpenCV 无需模型 | `downloads.sh`、`configs/`、`createLineSegmentDetector()`、`HoughLinesP()` | 中 | MVP 1 天；增强 2–3 天 |
| 中高 | LaMaciteturn14view11turn16view6turn42search1 | 6 | 单帧残差修复；适合补足多帧融合之后留下的小空洞与局部破绽 | 仓库含 License 文件，本轮未单独核验条款 | 有 big-lama 权重与命令示例 | `bin/predict.py` | 低中 | MVP 0.5–1 天 |
| 中高 | E2FGVIciteturn14view13turn25view4turn25view5turn41search3 | 6 | 视频级时序修补；当网面摆动、相机移动大、单帧修补闪烁时更稳 | CC BY-NC 4.0 | 有预训练模型；有中文 README | `test.py`、`release_model/`、`README_zh-CN.md` | 中高 | 原型 2–4 天 |
| 中 | STTNciteturn14view12turn16view7turn24view3 | 6 | 视频 inpainting 基线；比 E2FGVI 更老但更容易理解和替换 | MIT | 有 YouTube-VOS 预训练模型 | `test.py`、`configs/` | 中 | 原型 1–2 天 |
| 中 | BlenderProc + Kornia/OpenCVciteturn14view14turn24view5turn11search6turn11search10turn24view6 | 7 | 程序化生成绿网 alpha 层、风摆动、透视变化、遮挡数据；支持训练/对标 | GPL-3.0 + Apache 2.0/Apache 2.0 | 示例多 | `examples/basics/basic/main.py`、`examples/advanced/random_backgrounds/` | 中 | 增强版 3–5 天 |

### 候选库/模型评分表

| 候选 | 功能覆盖 | 易用性 | 许可证友好度 | 预训练/示例可得性 | 适合 MVP | 适合研究 | 适合生产 |
|---|---|---|---|---|---|---|---|
| OpenCVciteturn40view0turn21search4turn40view3turn42search5 | 高 | 高 | 高 | 中 | 高 | 高 | 高 |
| LoFTR + Korniaciteturn14view0turn31view2turn24view6 | 中高 | 中 | 高 | 高 | 高 | 高 | 中 |
| PyMattingciteturn14view3turn31view0turn24view7 | 中 | 高 | 高 | 高 | 高 | 中 | 高 |
| GCA-Mattingciteturn24view9turn16view4 | 中高 | 中 | 中 | 高 | 中 | 高 | 中 |
| FBA_Mattingciteturn14view6turn16view5 | 高 | 中 | 高 | 中高 | 中 | 高 | 中 |
| HAWP / SOLD2citeturn14view9turn14view10turn24view0turn24view1 | 中 | 中低 | 高 | 中 | 中 | 高 | 中 |
| LaMaciteturn14view11turn16view6turn42search1 | 中 | 高 | 中 | 高 | 高 | 中 | 中高 |
| E2FGVIciteturn14view13turn25view4turn41search3 | 高 | 中 | 低 | 高 | 中 | 高 | 中 |
| STTNciteturn14view12turn16view7turn24view3 | 中 | 中 | 高 | 高 | 中 | 高 | 中 |
| BlenderProcciteturn14view14turn24view5turn11search6 | 中 | 中 | 中低 | 高 | 低 | 高 | 中 |

## 详细调研

**视频/图像配准与平面对齐**

| 推荐项 | 功能说明 | 适用场景 | 优点 | 缺点 | 关键路径/使用建议 | 实现难度与依赖 |
|---|---|---|---|---|---|---|
| OpenCV 单应 + ORB/SIFTciteturn40view0turn40view1turn40view2 | 用特征点匹配后 `findHomography` 做平面对齐；需要至少四个正确对应点，并返回 RANSAC inlier mask | 小位移、立面近似平面、纹理较足 | 轻量、可解释、最适合做 MVP | 遇到重复杆件/低纹理/大视差容易误配 | 先 ORB，难例再切 SIFT；用 inlier 比例筛掉坏帧 | 低；仅依赖 OpenCV |
| ECC 直接配准citeturn21search4turn21search1 | `findTransformECC` 基于强度相似度直接优化 warp | 曝光变化不大、局部纯平面、希望不用点特征 | 对纹理弱区域也能工作；配合 mask 很实用 | 初始化差时容易失败；大位移不稳 | 先用 ORB/LoFTR 粗对齐，再 ECC 细配准 | 低中；OpenCV |
| LoFTR + Korniaciteturn14view0turn16view0turn31view2turn20search8 | Transformer 式 detector-free dense matching | 杆件重复、低纹理墙面、大位移 | 对低纹理和弱局部纹理更鲁棒 | 推理更重；仍需 RANSAC/几何模型兜底 | 用 LoFTR 产出对应点，再估计 homography 或局部 piecewise warp | 中；PyTorch/Kornia |
| RAFT / 经典光流citeturn27search0turn20search1turn41search4 | 稠密光流用于局部运动估计与局部对齐 | 网面摆动、轻微非刚体背景、相机平移较多 | 有利于后续 patch fusion 与视频修补 | 计算量更高；对遮挡区域要做置信控制 | 只在 homography 残差大的区域启用局部 flow 修正 | 中高；PyTorch 或 OpenCV |
| hloc / 局部特征管线citeturn28view0turn28view1turn28view2 | 模块化组织提特征、匹配、可视化与 pairs 管理 | 你要把 demo 做成“可扩展实验框架”时 | 复用性好，便于替换 matcher | 对单视频小项目略重 | 可借用 `hloc/match_features.py`、`hloc/pairs_from_retrieval.py` 的组织方式 | 中 |
| Piecewise affine / mesh warp 示例citeturn29view0turn29view1turn21search3 | 三角剖分或网格变形对齐 | 绕角、视差明显、单应不够用 | 能处理局部几何差异 | 工程调参更多；无统一官方“最佳库” | MVP 先不用；当残差热图显示单应失败再引入 | 中高 |

**多帧融合与鲁棒合成**

| 推荐项 | 功能说明 | 适用场景 | 优点 | 缺点 | 使用建议 | 实现难度 |
|---|---|---|---|---|---|---|
| WACV 2023 多帧 de-fencing 论文citeturn30view0turn30view1 | 明确把问题拆成 flow-guided alignment + keyframe reconstruction，并强调 5-frame burst 的现实可行性 | 你要定义方法学与评测目标时 | 和你的任务最接近 | 我未检索到官方代码；需自行复现 | 直接借鉴“短 burst + 对齐 + 只重建关键帧”的范式 | 中高 |
| 2StageAlignciteturn32view0turn33view0 | patch-level + pixel-level 两阶段对齐与融合 | 大位移 burst 融合 | 对“大偏移小窗口”很有参考价值 | 依赖旧版 PyTorch/可变形卷积生态 | 不建议直接搬全仓库；建议借鉴其“先 patch、后 pixel”的思路 | 高 |
| Burstormerciteturn32view1turn33view1 | burst 对齐与特征融合 transformer | 研究版、多帧恢复 | 参考价值高，适合后续论文化 | 不适合快速 demo；训练/推理都偏重 | 只借其“burst-wide communication + alignment module”设计思想 | 高 |
| 自实现 weighted temporal median / patch fusion | 对齐后按绿网置信、alpha、不一致性、配准残差做加权中值/鲁棒统计 | 绝大多数 MVP 场景 | 简单、可解释、和结构保护可以自然耦合 | 没有现成通用轻量库；需要自己写 | 这是最推荐的 MVP 融合核心 | 低中 |

**半透明前景分离与 alpha matting**

| 推荐项 | 功能说明 | 适用场景 | 优点 | 缺点 | 关键路径/使用建议 | 实现难度 |
|---|---|---|---|---|---|---|
| PyMattingciteturn14view3turn31view0turn31view1turn23search5 | closed-form、KNN、random walk 与 foreground estimation | 你已经能从绿色得到粗 trimap | 轻量、直接、非常适合非人像绿网 | 质量受 trimap 影响大 | 先用 HSV/ExG 得粗 trimap，再跑 PyMatting 出 alpha | 低 |
| GCA-Mattingciteturn24view9turn16view4turn25view2turn22search10 | Guided Contextual Attention，高质量细节 alpha | 网丝细、边缘复杂、需要更平滑过渡 | 细节比 classical 更好 | 预训练来自 Adobe 数据，商业使用要核验模型许可 | 适合做 PyMatting 的升级版 | 中 |
| FBA_Mattingciteturn14view6turn16view5turn22search3 | 同时输出 foreground/background/alpha | 既要 alpha 又要前景去污染 | 对半透明区域的 F/B 解释更完整 | trimap 仍是前提 | 很适合“绿网去除 + 去边缘绿染” | 中 |
| MODNetciteturn17view0turn18view0turn22search1 | trimap-free 实时 portrait matting | 若你想快速试单帧 alpha 网络 | 上手快、demo 友好、Apache 2.0 | 明确是 portrait matting；对绿网这种非人像前景并非最优域 | 不建议作为主线，只建议做对比基线 | 低中 |
| RVM / BackgroundMattingV2citeturn35view0turn35view1 | 视频 matting / 需要背景帧的 matting | 若现场可采集“无网背景”或你需要研究时序 alpha | RVM 有时序记忆；BackgroundMattingV2 对有背景参考很强 | 都偏人像/背景 matting 设定，不是你任务的天然匹配 | 作为“有背景辅助”特例方案补充即可 | 中 |

**绿幕/有色半透明遮挡去除**

| 推荐项 | 功能说明 | 适用场景 | 优点 | 缺点 | 使用建议 | 实现难度 |
|---|---|---|---|---|---|---|
| FBA_Mattingciteturn14view6turn22search3 | 直接给 F/B/Alpha，可用于去除绿网染色边 | 半透明边缘、色串明显 | 最贴近“decontamination” | 需要 trimap | alpha 后直接用预测 foreground 替代污染像素 | 中 |
| foreground_predictionciteturn37view0 | inverse compositing 的前景颜色恢复 | 已有 alpha，但前景发绿 | 专门针对 foreground color prediction | 仓库未显示明确许可证；生态较小 | 适合作为 FBA 后处理或替代实验 | 中 |
| PyMatting foreground estimationciteturn14view3turn31view0 | closed-form / multi-level foreground extraction | 已得到可用 alpha | 极轻量，足够做工程基线 | 极端复杂颜色混叠时不如深度模型 | 先做这个，性价比最高 | 低 |
| DehazeFormer / AOD-Netciteturn14view7turn25view0turn14view8turn25view7 | 单图去雾，适合低频 veil removal 类问题 | 整体发绿、低频雾幕感明显 | 可作为绿纱低频污染的后处理 | 不是为“网状遮挡”设计，若先做会伤杆件 | 只建议在**保护掩膜外**做轻量色偏补偿，不宜主流程直接用 | 中 |

**线结构/杆件检测与保护**

| 推荐项 | 功能说明 | 适用场景 | 优点 | 缺点 | 使用建议 | 实现难度 |
|---|---|---|---|---|---|---|
| OpenCV LSD / HoughLinesPciteturn40view3turn6search7 | 检测线段并画粗形成 protection mask | 杆件直、对比度尚可 | MVP 最强选择 | 遇到强遮挡和重复结构会漏检/断裂 | 先做长度、方向、重复密度筛选，再膨胀成保护区 | 低 |
| HAWPciteturn14view9turn24view0 | wireframe parsing | 杆件、框架、建筑线条复杂时 | 对结构化线框更鲁棒 | 推理更重 | 适合替代或补充 OpenCV 线检测 | 中 |
| SOLD2citeturn14view10turn24view1 | line detection + description + matching | 需要跨帧匹配线段时 | 对遮挡条件下的 line matching 有优势 | 工程比 Hough/LSD 重 | 用于多帧一致性筛线，而不是首发检测 | 中高 |

**多帧/视频 inpainting 与残差修复**

| 推荐项 | 功能说明 | 适用场景 | 优点 | 缺点 | 关键路径/使用建议 | 实现难度 |
|---|---|---|---|---|---|---|
| LaMaciteturn14view11turn16view6turn42search1 | 大 mask 单帧修复，对周期结构表现强 | 多帧融合后仍有小洞或残缺 | 上手最快，命令最直接 | 单帧会闪烁 | 只修补“剩余小孔洞”，不要从头替代多帧融合 | 低中 |
| STTNciteturn14view12turn16view7turn24view3 | 空间-时间联合 patch attention 视频修复 | 要求时序一致 | 经典、易懂、MIT | 模型较老 | 适合做视频修复基线或对照实验 | 中 |
| E2FGVIciteturn14view13turn25view4turn25view5turn41search3 | flow-guided video inpainting | 相机运动大、单帧闪烁明显 | 官方实现成熟；任意分辨率 HQ 版本可用 | 非商用许可限制明显 | 作为增强版主力视频修复器很合适 | 中高 |
| EdgeConnectciteturn39view0turn38search8 | 先 edge、后 RGB 的结构引导修补 | 你特别怕杆件边缘被修坏 | 结构感好 | CC BY-NC 4.0，不适合直接商用 | 更适合做对照或受限实验 | 中 |

**合成数据生成工具**

| 推荐项 | 功能说明 | 适用场景 | 优点 | 缺点 | 使用建议 | 实现难度 |
|---|---|---|---|---|---|---|
| BlenderProcciteturn14view14turn11search6turn11search10 | 程序化渲染、随机背景、相机位姿与光照 | 你要做合成训练集、可控 ablation | 3D/渲染能力强，例子多 | 学习成本高，GPL-3.0 | 用来生成“脚手架+绿网 alpha+风摆动”合成序列最合适 | 中 |
| Kornia / OpenCV 合成citeturn14view15turn10search18turn21search3 | 2D 透视、仿射、颜色扰动、alpha 合成 | 快速做 MVP 级合成数据 | 速度快、写起来短 | 真实感逊于 BlenderProc | 先 2D 合成，再用少量真实视频校准 | 低中 |
| chen-du/De-fencing 数据集与 2018 论文citeturn13view0turn13view1 | 645 张 fence segmentation 数据与视频 de-fencing 思路 | 做任务定义与评测参考 | 离“网状遮挡”最近的公开老资源 | 数据域不是施工绿网；repo 更偏数据集而非完整实现 | 可借其 mask 标注与时序 refinement 思路 | 中 |

**集成示例与 end-to-end 项目**

最接近完整 pipeline 的公开学术参考是 2018 年的视频 de-fencing 工作与 2023 年的多帧 de-fencing 论文。前者公开了 fence segmentation dataset，并明确把任务拆成 segmentation + temporal refinement + optical-flow recovery；后者则改成 5 帧 burst 场景，强调 flow-guided alignment 与 keyframe reconstruction 的效率和实用性。就我本轮检索结果看，**2023 年方法未直接给出官方代码链接**，因此不适合直接拿来“clone 即跑”，更适合作为你的 pipeline 设计蓝图。citeturn13view0turn13view1turn30view0turn30view1

## 集成示例代码片段与伪代码

下面的示例都以“**先把视频拆帧，围绕一张参考帧做对齐与融合**”为前提。对于你的任务，我的建议是：**先做 ORB 基线；失败样本再切 LoFTR；alpha 先跑 PyMatting/GCA；结构保护先用 LSD/Hough；残差先上 LaMa。** 这些最小示例分别对应官方教程或作者 demo。citeturn40view0turn14view0turn31view0turn16view4turn16view6

```bash
# 建议先建一个通用环境
conda create -n scaffold-denet python=3.10 -y
conda activate scaffold-denet

# 基础库
pip install opencv-python numpy matplotlib scipy scikit-image

# LoFTR / Kornia
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install kornia

# PyMatting
pip install pymatting

# 若要跑 GCA-Matting demo
git clone https://github.com/Yaoyi-Li/GCA-Matting.git

# 若要跑 LaMa
git clone https://github.com/advimman/lama.git

# 若要跑 E2FGVI
git clone https://github.com/MCG-NKU/E2FGVI.git
```

以上命令分别对应官方或作者给出的安装入口。GCA-Matting 通过 `demo.py` 运行，LaMa 通过 `bin/predict.py` 运行，E2FGVI 通过 `test.py` 配合 `release_model` 运行。citeturn16view4turn16view6turn25view5

```python
# LoFTR + homography 的最小示例
import cv2
import numpy as np
import torch
import kornia as K
import kornia.feature as KF

def load_gray_tensor(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    ten = K.image_to_tensor(img, False).float() / 255.0  # 1xHxW
    return img, ten.unsqueeze(0)  # 1x1xHxW

img0_np, img0 = load_gray_tensor("ref.png")
img1_np, img1 = load_gray_tensor("nbr.png")

device = "cuda" if torch.cuda.is_available() else "cpu"
matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()

with torch.no_grad():
    out = matcher({
        "image0": img0.to(device),
        "image1": img1.to(device),
    })

mkpts0 = out["keypoints0"].cpu().numpy()
mkpts1 = out["keypoints1"].cpu().numpy()
mconf  = out["confidence"].cpu().numpy()

# 置信度过滤
keep = mconf > 0.5
mkpts0, mkpts1 = mkpts0[keep], mkpts1[keep]

if len(mkpts0) >= 8:
    H, inlier = cv2.findHomography(mkpts1, mkpts0, cv2.RANSAC, 3.0)
    aligned = cv2.warpPerspective(img1_np, H, (img0_np.shape[1], img0_np.shape[0]))
    cv2.imwrite("aligned_loftr.png", aligned)
else:
    raise RuntimeError("LoFTR 匹配点不足，建议退回 ORB 或扩大帧间距搜索。")
```

LoFTR 官方仓库给出了 `demo_loftr.py` 和 Kornia 集成入口；Kornia 官方教程也提供了 LoFTR matching 与 stitching 示例。citeturn16view0turn14view0turn31view2

```python
# ORB + homography 的最小示例
import cv2
import numpy as np

ref = cv2.imread("ref.png", cv2.IMREAD_GRAYSCALE)
nbr = cv2.imread("nbr.png", cv2.IMREAD_GRAYSCALE)

orb = cv2.ORB_create(nfeatures=3000)
kp1, des1 = orb.detectAndCompute(ref, None)
kp2, des2 = orb.detectAndCompute(nbr, None)

if des1 is None or des2 is None:
    raise RuntimeError("ORB 特征不足。")

matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
matches = matcher.knnMatch(des1, des2, k=2)

good = []
for m, n in matches:
    if m.distance < 0.75 * n.distance:
        good.append(m)

if len(good) >= 10:
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 3.0)
    aligned = cv2.warpPerspective(nbr, H, (ref.shape[1], ref.shape[0]))
    cv2.imwrite("aligned_orb.png", aligned)
else:
    raise RuntimeError("有效匹配不足，建议改用 LoFTR。")
```

OpenCV 官方说明中，ORB 适合低功耗设备与拼接场景，`findHomography` 返回 RANSAC inlier mask。citeturn40view2turn40view0

```python
# OpenCV + LSD/Hough 生成脚手架保护掩膜
import cv2
import numpy as np

img = cv2.imread("ref.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

protect = np.zeros(gray.shape, np.uint8)

# 先尝试 LSD
lines = None
try:
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    result = lsd.detect(gray)
    if result is not None:
        lines = result[0]
except Exception:
    lines = None

def draw_filtered_line(mask, x1, y1, x2, y2, thickness=7):
    length = np.hypot(x2 - x1, y2 - y1)
    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
    # 只保留比较长、近似水平/垂直/斜撑方向的线
    if length > 40 and (
        abs(angle - 0) < 12 or abs(angle - 90) < 12 or
        abs(angle - 45) < 12 or abs(angle - 135) < 12
    ):
        cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, thickness)

if lines is not None:
    for ln in lines[:, 0, :]:
        x1, y1, x2, y2 = ln
        draw_filtered_line(protect, x1, y1, x2, y2, thickness=7)
else:
    # Hough 回退
    edges = cv2.Canny(gray, 50, 150)
    hough = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60,
                            minLineLength=40, maxLineGap=10)
    if hough is not None:
        for ln in hough[:, 0, :]:
            x1, y1, x2, y2 = ln
            draw_filtered_line(protect, x1, y1, x2, y2, thickness=7)

# 加粗保护区，防止后续融合“吃掉”杆件边缘
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
protect = cv2.dilate(protect, kernel, iterations=1)
cv2.imwrite("protect_mask.png", protect)

overlay = img.copy()
overlay[protect > 0] = (0, 0, 255)
vis = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
cv2.imwrite("protect_vis.png", vis)
```

OpenCV 文档给出了 LSD 的 `detect`/`drawSegments` 接口；需要注意某些旧版 OpenCV 曾因许可证冲突移除过 LSD，较新的版本已恢复。citeturn40view3turn42search5

```bash
# GCA-Matting 最小示例
git clone https://github.com/Yaoyi-Li/GCA-Matting.git
cd GCA-Matting
pip install -r requirements.txt

# 下载作者提供的 checkpoint 到 checkpoints/gca-dist-all-data/
# 下面的输入需要：原图目录 + trimap 目录
python demo.py \
  --config=config/gca-dist-all-data.toml \
  --checkpoint=checkpoints/gca-dist-all-data/gca-dist-all-data.pth \
  --image-dir=demo/input_lowres \
  --trimap-dir=demo/trimap_lowres/Trimap3 \
  --output=demo/pred/Trimap3/
```

GCA 官方 README 明确给出了 `demo.py` 的运行方式、配置文件路径以及 checkpoint 目录结构。citeturn16view4turn25view2

```text
# patch-based 跨帧加权融合伪代码
Input:
  reference frame I0
  aligned neighbor frames {It}
  green confidence maps {Gt}      # 越大越像绿网
  alpha mattes {At}               # 越大越像遮挡/半透明网
  alignment confidence {Ct}       # 来自 RANSAC inlier / reprojection / flow consistency
  scaffold protection mask P      # 杆件保护，1 表示不可改
  patch radius r

For each pixel x in reference:
  if P[x] == 1:
      O[x] = I0[x]                # 杆件区域优先保留参考帧，避免被“抹平”
      continue

  candidates = []
  For each frame t in temporal window:
      if aligned frame It is valid at x:
          patch_consistency = NCC( patch(It, x, r), patch(I0, x, r), ignore=P )
          valid_score = Ct[x] * (1 - Gt[x]) * (1 - At[x]) * max(patch_consistency, 0)
          if valid_score > tau:
              candidates.append( (It[x], valid_score) )

  if len(candidates) >= K:
      O[x] = weighted_median(candidates)
  else:
      O[x] = I0[x]   # 先保守回退，后续交给 LaMa / E2FGVI 修补

Post-process:
  1) 对 O 中“空洞且非保护区”做 connected components
  2) 小孔洞 -> LaMa
  3) 大孔洞或连续帧闪烁 -> E2FGVI / STTN
```

这个伪代码对应的工程思想是：**把“是否像绿网”“是否像杆件”“是否对齐可靠”同时纳入同一个像素权重里**，不追求“强行一次填满”，而是优先做可信融合，再把剩余少量孔洞交给修补器。多帧 de-fencing 论文与 burst alignment 论文都支持这种“先对齐、再局部鲁棒合成”的设计方向。citeturn30view0turn32view0turn32view1

## 可视化与交付物清单

建议你把中间结果做成一套固定的 debug 面板，而不是只盯最终图。对这种问题，**中间可视化比最终指标更重要**。

建议至少输出以下五类中间结果：

1. **配准结果**  
   显示参考帧与邻帧的关键点、inlier、warp 后差分图、checkerboard overlay。  
   工具建议：`opencv` 画匹配连线，`matplotlib` 画差分热图。OpenCV 的 `findHomography` 和 `findTransformECC` 都很适合和这类可视化绑定。citeturn40view0turn21search4

2. **绿网置信图**  
   同时显示 HSV/ExG 粗置信图、alpha matte、最终 unknown trimap。  
   工具建议：`matplotlib` 伪彩热图；保存为 `green_conf_XXXX.png`、`alpha_XXXX.png`。

3. **脚手架保护图**  
   显示 LSD/Hough/HAWP 检出的线，以及膨胀后的 protection mask。  
   工具建议：`opencv` 覆盖到原图，用红色可视化保护区域。citeturn40view3turn14view9

4. **融合权重热图**  
   显示每帧在每个像素的有效权重、可用帧数统计、被拒绝帧比例。  
   工具建议：`matplotlib` heatmap；必要时把 temporal valid count 直接编码成灰度图。

5. **最终对比图/视频**  
   至少保留“原始参考帧 / 绿网置信 / 保护图 / 融合结果 / 修补后结果”五联图。  
   工具建议：`opencv` 拼图导出；最后用 `ffmpeg` 合成 debug 视频。

建议交付物可以固定为：

- `aligned_debug.mp4`
- `green_confidence.mp4`
- `protect_mask.mp4`
- `fusion_weights.mp4`
- `final_compare.mp4`
- `per_frame/` 下的 PNG 中间结果
- 一个 `report.md` 记录参数、失败样例与阈值

建议用一个简单流程图把 pipeline 固化下来：

```mermaid
flowchart LR
A[输入视频] --> B[参考帧选择]
B --> C[LoFTR/ORB/ECC 对齐]
C --> D[绿网置信图与 trimap]
D --> E[PyMatting / GCA / FBA alpha]
C --> F[LSD/Hough/HAWP 杆件保护]
E --> G[跨帧加权融合]
F --> G
G --> H[LaMa 小孔修补]
G --> I[E2FGVI / STTN 时序修补]
H --> J[最终输出]
I --> J
```

## 实施路线与时间估计

### 场景适配建议

| 场景 | 推荐对齐 | 推荐分离 | 推荐修补 | 备注 |
|---|---|---|---|---|
| 小位移、相机基本平移、外立面接近平面 | ORB + homography，必要时 ECC 细化 | PyMatting 或 GCA | LaMa | 最适合先做 MVP |
| 大位移、低纹理、重复杆件多 | LoFTR + RANSAC | GCA 或 FBA | LaMa / E2FGVI | 先做强匹配，再做 trimap |
| 绕角、透视变化明显、单应失败 | LoFTR + 局部 flow / piecewise affine | GCA/FBA | E2FGVI | 这类必须允许局部 warp |
| 网面摆动明显、风大、半透明变化快 | 稀疏全局 + 局部光流 | FBA + foreground estimation | E2FGVI / STTN | temporal median 窗口应缩短 |
| 若能额外采到“无网背景”或历史清洁背景 | 粗配准即可 | BackgroundMattingV2 可作特例 | 轻量修补 | 这是特殊福利条件，不应作为主假设 |

### 简短实施路线

**MVP 路线**  
先只做“单参考帧重建”，不追求全视频同时恢复。步骤是：抽取 5–9 帧短窗口；ORB/LoFTR 对齐到参考帧；HSV/ExG 生成粗绿网置信图；PyMatting 生成 alpha；LSD/Hough 生成杆件保护掩膜；做 weighted temporal median；最后用 LaMa 修掉剩余小孔。这个版本最有希望在 3–5 天内由 1 名工程师完成。citeturn40view0turn14view0turn14view3turn40view3turn14view11

**增强版路线**  
把 PyMatting 升级成 GCA 或 FBA，把线检测从 LSD/Hough 升级为 OpenCV + HAWP 的双模检测，并引入 E2FGVI 做时序修补；同时为不同摄像机运动模式加参考帧自动选择和坏帧剔除。这个阶段更像可演示原型，通常需要 2–3 周。citeturn16view4turn14view6turn14view9turn14view13

**研究版路线**  
用 BlenderProc 与 2D compositing 生成“脚手架 + 绿网 + 风摆动 + 透视变化”的合成数据，针对你的场景做专门 fine-tune；并尝试把 protection mask、green confidence、alpha matte 一起喂给视频修补器或自定义 burst fusion 网络。这个阶段适合做论文或产品化积累，时间通常按 4–8 周估计。citeturn14view14turn11search10turn32view0turn32view1

**我最建议你优先实现的 8 个资源**  
OpenCV、LoFTR/Kornia、PyMatting、GCA-Matting、FBA_Matting、OpenCV LSD/Hough、LaMa、E2FGVI。前六个足够完成一个有说服力的小 demo；后两个用于把 demo 从“能看”拉到“更稳”。citeturn40view0turn14view0turn14view3turn16view4turn14view6turn40view3turn14view11turn14view13