# Color is All You Need

## 文件目录
```
test/end/
├── config.py                Core 和 Branch 共享参数 (TARGET, FPS)
│
├── core/                    ── 颜色提取核心
│   ├── config.py             core 管线参数 (显著性/SLIC/KMeans/预去重)
│   ├── color.py              analyze_image → (palette, idx_map)
│   ├── region.py             IS-Net-Anime 显著性检测
│   ├── model/IS-Net-Anime/   显著性模型
│   └── test_color.py         Core 单元测试 + 可视化
│
├── branch/
│   ├── motion/               ── 运动分析与流式传输
│   │   ├── config.py          motion 参数 (MeanShift/流式决策/scene)
│   │   ├── preprocess.py      frames/ → core管线 → data/ 缓存
│   │   ├── frames/            204帧视频源
│   │   ├── data/              预处理缓存
│   │   │
│   │   ├── image/             ── 帧级描述 / 流式传输
│   │   │   ├── policy.py       粗簇构建 + 4规则决策 (KF/Delta/Skip)
│   │   │   ├── rebuild.py      BFS重建 + 对比评估
│   │   │   └── test_image.py   测试入口 (输出对比图+视频+热力图)
│   │   │
│   │   └── scene/             ── 镜头级描述 / 时序精炼
│   │       ├── smooth.py       全局调色板 + 三分量rank中值平滑
│   │       ├── rebuild.py      镜头级BFS + delta分析 + 可视化
│   │       └── test_scene.py   测试入口 (输出对比图+视频+热力图)
│   │
│   ├── space/                ── 颜色空间中的映射学习 (RankCNN)
│   │   ├── model.py           RankCNN (651参数, 通用架构)
│   │   ├── train.py           训练入口 (读 dataset/ 中的 .npz)
│   │   ├── dataset/           训练数据暂存区
│   │   │
│   │   └── type/
│   │       ├── refine/        ── 跨模态映射: 原图 rank → 线稿 rank
│   │       │   ├── dataset.py   构建数据集 (原图+Anime2Sketch线稿)
│   │       │   ├── infer.py     推理 + 对照 Anime2Sketch
│   │       │   ├── input/       训练图片
│   │       │   └── exam/        泛化测试样本
│   │       │
│   │       └── extend/       ── 跨粒度映射: 粗色 rank → 细色 rank
│   │           ├── dataset.py   构建数据集 (两层MeanShift)
│   │           ├── infer.py     推理 + 粗→细对比
│   │           ├── input/       帧源
│   │           └── exam/        泛化测试样本
│
└── summary.md               项目总览

## 核心思想
### core（管线）
1. 显著性检测（region.py）
    - 采用IS-Net-Anime进行前背景的分离
2. 颜色划分（color.py）
    - 先用SLIC分别划分前背景（空间），再用Kmeans得到分类多层调色板（颜色）
        **采用SLIC是用其贴合边界的能力，采用Kmeans是用其找准颜色的能力，两者共同保证颜色与区域的一致性和丰富性**
        - 前景
            - 前景全局调色板（A种颜色）
                - 对前景采用Kmeans聚类，K=4×A
                    **为了保证区域不被过分的分割成单一的A种颜色导致失去精度**
                - 取像素数最多的前A种作为全局调色板颜色
            - 前景局部调色板（B种颜色）
                - 用SLIC初始超像素虚拟颜色计数，快速合并 $\log_2{B}$ 次
                    **为了减少不必要的合并**
                - 对超像素块进行Kmeans聚类，K=B
                - 计算最小色矩，小于阈值则继续合并，直到大于阈值
                    **保证了颜色的精度，但是颜色在不同区域中可以重复，由预去重解决**
        - 背景
            - 背景调色板（C种颜色），复用局部调色板的逻辑
        - 总调色板：对以上取得的所有颜色进行预去重，不排序进行编码，为每一个像素指定一个颜色编码
            **不进行排序是因为各个的branch对编码的排序的要求不同，既是强调也是为了减少开销**

        **划分的主要目的是让前景可以探索到更多的颜色，没有采用全局的Kmeans/MeanShift是为了保护弱小的颜色**

### branch（应用分支）
#### motion — 运动分析与流式传输
motion 分为两个对等的分支，共享同一套颜色编码管线：

**image（帧级）** — 忠于帧，逐帧实时决策
- 粗簇构建: core输出(~110色) → MeanShift(IMAGE_MS_BANDWIDTH) → 粗簇(按亮度排序)
- 保护色机制: 稀有+高频色不被合并，平衡压缩率与保真度
- 4 规则流式决策:
  ```
  1. gap ≥ MAX_GAP → 强制 KF（重置环境）
  2. gap ≥ MIN_GAP + (想KF或有pending) → 还账 KF
  3. 想KF但gap不足 → Skip（记pending）
  4. 否则 → Delta（更新prev）
  ```
- BFS 重建: 从不变边界向变化区域传播颜色
- Delta 编码: `diff = cur_group − prev_group` → zlib（亮度排序后 ΔID 小，压缩率高）

**scene（镜头级）** — 忠于镜头，离线全局精炼
- 核心发现: 93.7% 的帧间粗簇ID变化是振荡而非真实运动
- 三分量 rank 中值平滑: 对 `(rank_R, rank_G, rank_B)` 各做3帧中值
  - rank_R/G/B 与 RGB 空间双射，三维投票保留色相
  - 只对振荡像素(总变化/净位移 > 5)应用
- 结果: 26.8% 压缩 + 0 KF/59帧 → 纯delta流传输可行

#### space — 颜色空间中的映射学习
将 refine 和 extend 统一为 `space/`，核心思想是：

> **RankCNN 不关心输入数据的语义，给它不同的数据集，它就学到不同的映射。**

所有输入输出都在同一套三分量 rank 编码空间中进行：

```
全局调色板(MeanShift聚合) → 三分量 rank 编码(双射: 一个坐标↔一个颜色)
    ↓
输入图像 → core管线(pal+idx) → 全局调色板 → rank 坐标 → RankCNN → rank 坐标 → KDTree → 颜色
```

**RankCNN 模型** (651参数, 通用架构):
- 三流独立卷积 (4ch) + GroupNorm + Kaiming → 1×1 瓶颈融合 → 3ch 输出
- 输入输出都在 (rank_R, rank_G, rank_B) 归一化空间

**type/refine** — 跨模态映射: 原图 rank → 线稿 rank
- 输入: 原图经过核心管线 + 全局调色板编码
- 目标: Anime2Sketch 线稿经过核心管线 + 全局调色板编码
- 意义: 1.5KB 的模型解释 50MB 的 Anime2Sketch

**type/extend** — 跨粒度映射: 粗色 rank → 细色 rank
- 两层 MeanShift: FINE_BW=5 聚细色(~500), COARSE_BW=15 聚粗色(~50)
- 输入: 粗色 rank, 目标: 细色 rank
- 意义: 0.6K 参数学习粗→细映射, PSNR 提升 ~1.8dB
