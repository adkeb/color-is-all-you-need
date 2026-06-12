# Color is All You Need: Saliency-Guided Color-Space Compression and Reconstruction for Anime Video

**Author:**

徐洋 20300290037 数据集、实验设计

孙路勤 23307130369 代码开发与集成

邓君逸 23307130357 量化评估、对比实验、文档查找

管静怡 23301020098 论文撰写、指标分析、结果收集

## Abstract

Anime video contains a strong structural prior: much of its perceptual content is carried by a limited set of flat yet semantically organized colors, while high-frequency boundaries and small foreground accents remain visually important. We present **Color is All You Need**, a color-space representation that encodes each frame as a compact palette and a dense index map rather than as independent RGB pixels. The encoder first separates foreground and background with anime-oriented saliency estimation, then allocates color capacity through superpixel-aware clustering so that foreground colors, rare accents, and background regions are preserved under different budgets. The same representation supports three downstream operations: online video transmission through coarse color-cluster deltas, scene-level stabilization through rank-space temporal filtering, and compact neural color-space mappings with a 651-parameter RankCNN. Experiments on anime frames and clips show that most coarse-color temporal changes in a representative scene are oscillatory (93.7%), rank median smoothing reduces delta bytes by 26.8% while avoiding key-frame triggers over 59 transitions, and coarse-to-fine rank prediction improves PSNR by about 1.8 dB. These results suggest that a carefully constructed color space can serve as both a compression primitive and a learning interface for stylized video.
github:https://github.com/adkeb/color-is-all-you-need

## 1 Introduction

Conventional image and video representations treat pixels as the atomic signal. This is general, but it is not always the most natural interface for stylized animation. Anime frames often consist of clean regions, stable palettes, sharp contours, and visually critical foreground colors that occupy only a small fraction of the image. A global quantizer may compress these frames efficiently in an average-error sense, yet it can remove precisely the weak colors that make a character, shadow, highlight, or line transition readable.

This report studies a different hypothesis: for anime video, color itself can be the information carrier. Instead of transmitting or learning directly in RGB space, we first construct a palette-index representation. A frame is decomposed into a set of representative colors and an index map that assigns every pixel to one of those colors. The representation is deliberately not a generic global palette. It is saliency-guided, region-aware, and biased toward preserving foreground structure.

The resulting color space is useful beyond static compression. In a video stream, adjacent frames can be compared through coarse color-cluster maps, allowing deltas to describe meaningful palette transitions instead of raw pixel residuals. Within a scene, unstable cluster identities can be detected as temporal oscillations and smoothed in a rank coordinate system. For learning tasks, a very small convolutional network can operate on normalized rank maps rather than RGB pixels, enabling both cross-modal mapping from image color space to sketch color space and cross-granularity mapping from coarse colors back to fine colors.

The main contributions are:

- A saliency-guided palette-index encoder for anime frames that combines foreground/background separation, SLIC superpixels, KMeans color clustering, and ordered pre-deduplication.
- A color-cluster streaming method that transmits key frames and compressed deltas in a coarse palette space, with boundary-propagation reconstruction.
- A rank-space formulation in which temporal smoothing and tiny neural mappings operate on three normalized color-rank channels.
- Empirical evidence that the representation reduces temporal color noise and supports compact reconstruction and mapping tasks.

![Overview of the proposed representation and its downstream uses.](figure_overview.png)

## 2 Related Work

**Color quantization and clustering.** Palette-based image representations are closely related to vector quantization and KMeans clustering. Lloyd's least-squares quantization algorithm provides a classical basis for representative-codebook learning, while KMeans remains a practical tool for compact color modeling. MeanShift clustering is also relevant because it can group colors by density without fixing the number of clusters in advance.

**Superpixels and region-aware abstraction.** SLIC superpixels group spatially coherent pixels while respecting local boundaries. For anime, this property is useful because color regions are often semantically aligned with object parts. The proposed encoder uses superpixels as spatial containers and KMeans as the color estimator inside those containers, combining spatial consistency with color fidelity.

**Saliency and foreground-aware processing.** Foreground segmentation is a common prior for portrait, object, and anime image processing. We use an anime-oriented IS-Net segmentation model to allocate more color capacity to salient regions and reduce the risk that small foreground colors are absorbed into a global palette.

**Video coding and learned reconstruction.** Classical video codecs use key frames, predicted frames, and residuals. Our approach keeps this idea but changes the residual domain: deltas are computed over coarse color-cluster identifiers. The learning component is also intentionally small. Instead of training a large image-to-image network, RankCNN learns mappings in a low-dimensional color-rank space. Anime2Sketch is used as a public sketch target for the cross-modal task.

## 3 Method

### 3.1 Palette-Index Representation

Let a resized RGB frame be:

$$I_t \in [0,255]^{H \times W \times 3}.$$

The encoder maps the frame to a palette and an index map:

$$E(I_t)=(P_t,M_t), \quad P_t=\{p_k\}_{k=1}^{K_t}, \quad M_t(x)\in\{1,\ldots,K_t\}.$$

The reconstructed frame is obtained by table lookup:

$$\hat I_t(x)=P_t[M_t(x)].$$

The final index assignment uses nearest-neighbor matching under L1 color distance:

$$M_t(x)=\arg\min_k \lVert I_t(x)-p_k \rVert_1.$$

This representation separates color discovery from spatial ownership. The palette stores color hypotheses, while the index map stores dense structure.

### 3.2 Saliency-Guided Color Encoding

The encoder begins by estimating a foreground mask. Foreground and background are then processed with different color budgets. For the foreground, the method first builds a global foreground palette by clustering foreground pixels with an oversampled KMeans codebook and retaining the most frequent centers. This protects dominant character colors. It then extracts local foreground colors inside SLIC-based regions, excluding pixels already covered by global foreground colors so that the local palette focuses on residual detail.

Background colors are extracted with the same region-aware SLIC and KMeans mechanism but with a background-specific budget. Finally, colors are concatenated in priority order: foreground global colors, foreground local colors, and background colors. An ordered L1 pre-deduplication step removes near-duplicates while preserving the priority of earlier colors.

This design avoids a failure mode of global clustering: small but semantically important foreground colors are not forced to compete directly with large background regions.

![Saliency-guided color representation. The encoder separates foreground/background, forms spatial regions, extracts representative colors, and reconstructs the frame through palette lookup.](figure_core_representation.png)

### 3.3 Coarse-Cluster Streaming

For transmission, the fine palette is further grouped into coarse color clusters using MeanShift. Each palette color is mapped to a coarse group; each pixel therefore obtains a coarse cluster identifier. Groups are sorted by luminance so that neighboring identifiers tend to represent perceptually close colors, which improves delta compressibility.

A key frame transmits the palette and index map. A delta frame transmits the difference between current and previous coarse-cluster maps:

$$\Delta_t = C_t - C_{t-1}.$$

The delta is compressed with zlib. A stream controller selects among key frame, delta, and skip actions using a bounded key-frame interval and a cost comparison between delta bytes and key-frame bytes. During reconstruction, unchanged pixels are copied from the previous reconstruction. Changed regions are filled by a breadth-first propagation rule that chooses the fine color in the target coarse group most consistent with neighboring reconstructed colors.

![Online streaming reconstruction example. The right panel visualizes reconstruction error with amplified heat coloring.](figure_streaming_reconstruction.png)

### 3.4 Scene-Level Rank Smoothing

Online deltas are sensitive to small cluster-ID oscillations. For a fixed scene, we build global fine and coarse palettes across the frame range and encode every pixel trajectory in the coarse palette. A pixel is treated as oscillatory when its total temporal variation is much larger than its net displacement:

$$\rho(x)=\frac{\sum_{t=2}^{T} |C_t(x)-C_{t-1}(x)|}{\max(|C_T(x)-C_1(x)|,1)}.$$

For oscillatory pixels, smoothing is applied in a three-component rank space rather than directly on scalar cluster IDs. Each coarse color receives three ranks according to its R, G, and B ordering:

$$r(c)=(rank_R(c),rank_G(c),rank_B(c)).$$

A three-frame median is applied independently to each rank component, and the smoothed rank is mapped back to the nearest coarse color. This preserves hue relationships better than median filtering a single arbitrary cluster index.

![Scene-level smoothing example. Rank median smoothing reduces temporal color flicker while reconstructing fine colors with boundary propagation.](figure_scene_smoothing.png)

### 3.5 Rank-Space Learning

The same rank encoding also defines a compact learning space. Given a palette with \(K\) colors, each color is mapped to a normalized three-channel coordinate:

$$\phi(c)=\frac{(rank_R(c),rank_G(c),rank_B(c))}{K-1}.$$

RankCNN takes a three-channel rank image as input and predicts a three-channel rank image as output. The model uses three independent convolutional streams for the R, G, and B rank channels, followed by a 1x1 fusion layer. It contains 651 trainable parameters and is trained with an L1 objective:

$$\mathcal{L}(\theta)=\lVert f_\theta(X)-Y \rVert_1.$$

Two tasks are considered. In the refine task, the input is the original image rank representation and the target is an Anime2Sketch-derived sketch rank representation. In the extend task, the input is a coarse-color rank representation and the target is the fine-color rank representation. Both tasks use the same model; only the paired rank data changes.

![Rank-space learning examples. The top row shows cross-modal sketch prediction, and the bottom row shows coarse-to-fine color restoration.](figure_rank_space_tasks.png)

## 4 Experiments

### 4.1 Setup

All experiments operate at 320 x 180 resolution and use a 24 fps target rate for video interpretation. Quantitative measurements use PSNR for reconstruction quality and compressed byte counts for transmission cost. Delta byte counts are measured after zlib compression of color-cluster changes.

| Component | Setting |
|---|---|
| Working resolution | 320 x 180 |
| Foreground saliency threshold | 10 |
| Foreground global colors | 4 |
| Foreground local colors per region | 8 |
| Background colors per region | 12 |
| Color distance for pre-deduplication | L1 threshold 10 |
| Image-level MeanShift bandwidth | 10 |
| Scene fine/coarse MeanShift bandwidths | 5 / 15 |
| RankCNN parameters | 651 |

### 4.2 Temporal Compression Results

The scene-level experiment reveals that most apparent coarse-cluster changes are not persistent motion. Instead, 93.7% of coarse-ID changes are classified as oscillatory by the trajectory ratio test. Applying three-component rank median smoothing reduces compressed delta bytes by 26.8%. Under the configured key-frame threshold, the smoothed stream triggers 0 key frames across 59 frame transitions, indicating that a pure delta stream is feasible for that scene.

| Measurement | Result |
|---|---:|
| Oscillatory coarse-ID changes | 93.7% |
| Delta-byte reduction after rank smoothing | 26.8% |
| Key-frame triggers after smoothing | 0 / 59 transitions |
| Temporal filter | 3-frame median in RGB-rank space |

### 4.3 Rank-Space Learning Results

The same 651-parameter RankCNN is used for both rank-space tasks. In the coarse-to-fine task, the training palettes contain 41 coarse colors and 483 fine colors. Predicting fine ranks from coarse ranks improves PSNR by about 1.8 dB over the coarse-color input. In the sketch-refinement task, qualitative comparisons show that a tiny rank-space model captures large parts of the sketch mapping induced by Anime2Sketch while operating only on palette-derived coordinates.

| Task | Input | Target | Result |
|---|---|---|---|
| Refine | Original image rank | Sketch rank from Anime2Sketch | Low-parameter cross-modal approximation |
| Extend | Coarse-color rank | Fine-color rank | About +1.8 dB PSNR |
| Shared model | Three rank channels | Three rank channels | 651 parameters |

### 4.4 Discussion

The strongest empirical signal is that temporal instability in the coarse color space is highly structured. Direct cluster-ID deltas contain many reversible changes that do not correspond to meaningful object motion. Rank-space smoothing removes these changes without returning to RGB pixels. This supports the central claim: once a good color space is built, compression and reconstruction can be expressed as operations over colors, not over raw pixel intensities.

The RankCNN results point in the same direction. A model with only 651 parameters cannot learn general image semantics in RGB space, but it can learn useful transformations inside a constrained palette-rank representation. The representation therefore acts as an inductive bias: it removes much of the irrelevant pixel-level variability before either compression or learning begins.

## 5 Conclusion

Color is All You Need presents a unified color-space framework for anime image and video processing. By combining saliency-guided palette construction, region-aware clustering, coarse-cluster deltas, rank-space smoothing, and a tiny rank-space CNN, the method turns color into a compact intermediate representation for transmission, reconstruction, and mapping. The results show that anime video contains exploitable color regularities that are easier to model after foreground-aware color abstraction. This makes palette-index color space a promising interface between classical compression ideas and lightweight learned enhancement.

## References

1. Achanta, R., Shaji, A., Smith, K., Lucchi, A., Fua, P., and Suesstrunk, S. SLIC Superpixels Compared to State-of-the-Art Superpixel Methods. IEEE TPAMI, 2012. https://www.epfl.ch/labs/ivrl/research/slic-superpixels/
2. Comaniciu, D. and Meer, P. Mean Shift: A Robust Approach Toward Feature Space Analysis. IEEE TPAMI, 2002. https://dl.acm.org/doi/10.1109/34.1000236
3. Lloyd, S. Least Squares Quantization in PCM. IEEE Transactions on Information Theory, 1982. https://dl.acm.org/doi/10.1109/TIT.1982.1056489
4. BritishWerewolf. IS-Net-Anime model card. https://huggingface.co/BritishWerewolf/IS-Net-Anime
5. SkyTNT. anime-segmentation. https://github.com/SkyTNT/anime-segmentation
6. Xiang, X., Liu, D., Yang, X., Zhu, Y., and Shen, X. Anime2Sketch: A Sketch Extractor for Anime Arts with Deep Networks. https://github.com/Mukosame/Anime2Sketch
7. ICLR. Master Template. https://github.com/ICLR/Master-Template
