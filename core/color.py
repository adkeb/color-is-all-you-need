"""
颜色管线
========
功能: SLIC + KMeans 前/背景颜色提取 → 合并去重 → 扁平调色板 + 索引图

对外接口:
  analyze_image(img_rgb, mask=None) → (palette, idx_map)
    palette: [(R,G,B), ...]  全图去重调色板
    idx_map: (H,W) uint8     全图索引图, 每个像素对应 palette 中的一种颜色

内部函数（不对外暴露）:
  segment_foreground / segment_background → 前/背景区域划分
  _slic_merge_kmeans → SLIC + 合并 + KMeans 核心逻辑
  _pre_dedup → 合并跨区域相似色
"""
import cv2, numpy as np, math
from collections import defaultdict
from sklearn.cluster import KMeans
from core.config import (
    FG_MERGE_D, FG_SLIC_SIZE,
    FG_GLOBAL_COLORS, FG_LOCAL_COLORS,
    BG_MERGE_D, BG_SLIC_SIZE, BG_MAX_COLORS,
    MERGE_COLOR_MIN_DIST,
    PRE_DEDUP_THRESHOLD,
)
# ═══════════════════════════════════════════════════════════
#  颜色工具
# ═══════════════════════════════════════════════════════════

def l1(a, b):
    return abs(int(a[0])-int(b[0])) + abs(int(a[1])-int(b[1])) + abs(int(a[2])-int(b[2]))

# ═══════════════════════════════════════════════════════════
#  预去重: 合并跨区域相似色
# ═══════════════════════════════════════════════════════════

def _pre_dedup(colors, threshold):
    """顺序保留: 第一个出现的颜色优先, 后续 L1 < threshold 的相似色被丢弃

    Args:
        colors:    [(R,G,B), ...] 按优先级排序的输入颜色列表
        threshold: L1 距离阈值

    Returns:
        kept:      [(R,G,B), ...] 去重后的颜色列表（保持原顺序）
    """
    kept = []
    for c in colors:
        if all(l1(c, k) >= threshold for k in kept):
            kept.append(c)
    return kept

# ═══════════════════════════════════════════════════════════
#  SLIC
# ═══════════════════════════════════════════════════════════

def run_slic(img_bgr, mask, region_size):
    img = img_bgr.copy()
    if mask.any():
        avg = img[mask].mean(0).astype(np.uint8)
        img[~mask] = avg
    slic = cv2.ximgproc.createSuperpixelSLIC(img, cv2.ximgproc.SLICO, region_size, 10)
    slic.iterate(10)
    slic.enforceLabelConnectivity(5)
    raw = slic.getLabels()
    labels = np.full_like(raw, -1, dtype=np.int32)
    labels[mask] = raw[mask]
    uniq = sorted(set(labels[mask].tolist()) - {-1})
    mp = {o:n for n,o in enumerate(uniq)}
    for o,n in mp.items(): labels[labels==o] = n
    return labels, len(uniq)

# ═══════════════════════════════════════════════════════════
#  通用: SLIC → 平均色 → 合并 → KMeans
# ═══════════════════════════════════════════════════════════

def _slic_merge_kmeans(img_rgb, mask, slic_size, max_colors, merge_threshold, exclude_mask=None):
    """
    SLIC 超像素 → 平均色 → 热身合并(虚拟颜色) → KMeans+min-dist冻结 → (labels, n_regions, palettes)

    热身阶段(log2(max_colors)轮): 虚拟颜色(平均色)计数, 不做KMeans精修
    饱和阶段: KMeans(k=max) → 最小色间距<阈值则继续合并(颜色挤), ≥阈值则冻结
    """
    h, w = img_rgb.shape[:2]
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    slic_labels, n_sp = run_slic(img_bgr, mask, slic_size)
    all_sp = list(range(n_sp))

    # 每超像素平均色
    sp_color = {}
    for sid in all_sp:
        sp_mask = (slic_labels == sid)
        px_mask = sp_mask if exclude_mask is None else sp_mask & ~exclude_mask
        if px_mask.any():
            sp_color[sid] = tuple(img_rgb[px_mask].mean(0).astype(np.uint8))
        else:
            sp_color[sid] = None

    # 邻接表
    adj = defaultdict(set)
    for y in range(h-1):
        for x in range(w-1):
            for ny,nx in ((y+1,x),(y,x+1)):
                s1,s2 = slic_labels[y,x], slic_labels[ny,nx]
                if s1>=0 and s2>=0 and s1!=s2:
                    adj[s1].add(s2); adj[s2].add(s1)

    # Union-Find
    parent = list(range(n_sp)); sz = [1]*n_sp
    def find(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra==rb: return ra
        if sz[ra]<sz[rb]: ra,rb=rb,ra
        parent[rb]=ra; sz[ra]+=sz[rb]; return ra

    # ── 热身阶段: 按合并轮次合并 log2(max_colors) 轮 ──
    #   每个SP初始 count=0, 每次合并 count = max(a,b)+1
    #   低count的块优先合并, 达到 warmup_rounds 后热身结束
    bc = {sid: [sp_color[sid]] for sid in all_sp if sp_color[sid] is not None}
    merge_cnt = {sid: 0 for sid in all_sp}  # root → 合并轮次
    warmup_rounds = int(math.log2(max_colors))

    for _ in range(warmup_rounds):
        changed = False
        for sid in sorted(all_sp, key=lambda s: merge_cnt[find(s)]):
            r0 = find(sid)
            if r0 not in bc: continue

            for nid in list(adj.get(sid, set())):
                n0 = find(nid)
                if n0 == r0: continue
                if n0 not in bc: continue

                u = union(sid, nid)
                nxt = max(merge_cnt[r0], merge_cnt[n0]) + 1
                merge_cnt[u] = nxt
                if r0 != u: merge_cnt.pop(r0, None)
                if n0 != u: merge_cnt.pop(n0, None)

                # 合并虚拟颜色
                ca, cb = bc[r0], bc[n0]
                new_cols = [c for c in cb if all(l1(c,a) >= merge_threshold for a in ca)]
                bc[u] = ca + new_cols
                if r0 != u: bc.pop(r0, None)
                if n0 != u: bc.pop(n0, None)

                # 更新邻接
                adj[u] = adj.get(u, set()) | adj.get(r0, set()) | adj.get(n0, set())
                adj[u].discard(u)
                for old in (r0, n0):
                    if old != u and old in adj:
                        for nb in list(adj[old]): adj[nb].discard(old)
                        del adj[old]

                changed = True; break
        if not changed: break

    # ── 初始化: 用真实KMeans替换虚拟颜色 ──
    for root in set(find(s) for s in all_sp):
        if root not in bc: continue
        px_list = []
        for sp in all_sp:
            if find(sp) == root:
                sp_mask = (slic_labels == sp)
                if exclude_mask is not None:
                    sp_mask = sp_mask & ~exclude_mask
                if sp_mask.any():
                    px_list.append(img_rgb[sp_mask])
        if px_list:
            px = np.concatenate(px_list) if len(px_list) > 1 else px_list[0]
            unique_px = len(np.unique(px.reshape(-1, 3), axis=0))
            k = min(max_colors, len(px), unique_px)
            if k >= 1:
                km = KMeans(n_clusters=k, random_state=42, n_init='auto')
                km.fit(px.astype(np.float32))
                bc[root] = [tuple(np.clip(c,0,255).astype(np.uint8))
                            for c in km.cluster_centers_]

    # ── 饱和阶段: KMeans + min-dist 冻结 ──
    for _ in range(100):
        changed = False
        for sid in sorted(all_sp, key=lambda s: len(bc.get(find(s), []))):
            r0 = find(sid); ca = bc.get(r0, [])
            if not ca: continue

            if len(ca) >= max_colors:
                min_d = min(l1(ca[i], ca[j])
                           for i in range(len(ca))
                           for j in range(i+1, len(ca)))
                if min_d >= MERGE_COLOR_MIN_DIST:
                    continue

            for nid in list(adj.get(sid, set())):
                n0 = find(nid)
                if n0 == r0: continue
                cb = bc.get(n0, [])
                if not cb: continue

                new_cols = [c for c in cb if all(l1(c,a) >= merge_threshold for a in ca)]
                merged = ca + new_cols

                u = union(sid, nid); bc[u] = merged
                if r0 != u: bc.pop(r0, None)
                if n0 != u: bc.pop(n0, None)
                adj[u] = adj.get(u, set()) | adj.get(r0, set()) | adj.get(n0, set())
                adj[u].discard(u)
                for old in (r0, n0):
                    if old != u and old in adj:
                        for nb in list(adj[old]): adj[nb].discard(old)
                        del adj[old]

                # 饱和阶段: 同样修复 bc.pop
                px_list = []
                for sp in all_sp:
                    if find(sp) == u:
                        sp_mask = (slic_labels == sp)
                        if exclude_mask is not None:
                            sp_mask = sp_mask & ~exclude_mask
                        if sp_mask.any():
                            px_list.append(img_rgb[sp_mask])
                if px_list:
                    px = np.concatenate(px_list) if len(px_list) > 1 else px_list[0]
                    unique_px = len(np.unique(px.reshape(-1, 3), axis=0))
                    k = min(max_colors, len(px), unique_px)
                    if k >= 1:
                        km = KMeans(n_clusters=k, random_state=42, n_init='auto')
                        km.fit(px.astype(np.float32))
                        bc[u] = [tuple(np.clip(c,0,255).astype(np.uint8))
                                 for c in km.cluster_centers_]

                changed = True; break
        if not changed: break

    # 构建区域
    merged = defaultdict(list)
    for sid in all_sp: merged[find(sid)].append(sid)
    valid = [r for r,m in merged.items() if any((slic_labels==s).any() for s in m)]
    vn = {o:n for n,o in enumerate(sorted(valid))}
    labels = np.full((h,w), -1, dtype=np.int32)
    for sid in all_sp:
        root = find(sid)
        if root in vn: labels[slic_labels==sid] = vn[root]
    n_regions = len(valid)

    # 对每块 KMeans 找代表色
    palettes = {}
    for rid in range(n_regions):
        m = (labels == rid)
        px_mask = m if exclude_mask is None else m & ~exclude_mask
        px = img_rgb[px_mask]; n_px = len(px)
        if n_px == 0:
            palettes[rid] = []
            continue
        # 确保 k 不超过实际不同的颜色数
        unique_colors = len(np.unique(px.reshape(-1, 3), axis=0))
        k = min(max_colors, n_px, unique_colors)
        if k < 1: k = 1
        km = KMeans(n_clusters=k, random_state=42, n_init='auto')
        km.fit(px.astype(np.float32))
        # 如果 k < max_colors, 用最近的颜色填充剩余槽位
        cols = [tuple(np.clip(c,0,255).astype(np.uint8)) for c in km.cluster_centers_]
        while len(cols) < max_colors:
            cols.append(cols[-1])
        palettes[rid] = cols[:max_colors]

    return labels, n_regions, palettes

# ═══════════════════════════════════════════════════════════
#  前景管线
# ═══════════════════════════════════════════════════════════

def segment_foreground(img_rgb, mask_b):
    """
    Phase 1: KMeans(k=FG_GLOBAL_COLORS×4) → 取最大FG_GLOBAL_COLORS簇 → 全局调色板
    Phase 2: SLIC大区划分 → 合并 → 每区KMeans(k=FG_LOCAL_COLORS) → 局部调色板

    返回: (fg_labels, n_regions, fg_palettes, global_palette)
      fg_palettes[rid] = {"global_indices": [...], "local_colors": [...]}
    """
    h, w = img_rgb.shape[:2]
    fg_pixels = img_rgb[mask_b]
    n_fg_px = len(fg_pixels)

    # ── Phase 1: 全局调色板 ──
    if n_fg_px < FG_GLOBAL_COLORS:
        if n_fg_px == 0:
            # 完全无前景 → 灰色填充, 后续全部视为背景
            global_palette = [(128, 128, 128) for _ in range(FG_GLOBAL_COLORS)]
        else:
            # 前景像素太少, 直接用平均色填充全局调色板
            global_palette = [tuple(np.clip(fg_pixels.mean(0), 0, 255).astype(np.uint8))
                             for _ in range(FG_GLOBAL_COLORS)]
        global_covered = mask_b.copy()
        fg_labels = np.full((h, w), -1, dtype=np.int32)
        fg_labels[mask_b] = 0
        fg_palettes = {0: {"local_colors": []}}
        return fg_labels, 1, fg_palettes, global_palette

    k_global = max(FG_GLOBAL_COLORS * 4, FG_GLOBAL_COLORS)
    unique_fg = len(np.unique(fg_pixels.reshape(-1, 3), axis=0))
    k_global = min(k_global, n_fg_px, unique_fg)
    km_g = KMeans(n_clusters=k_global, random_state=42, n_init='auto')
    km_g.fit(fg_pixels.astype(np.float32))

    counts = np.bincount(km_g.labels_, minlength=k_global)
    top_idx = np.argsort(-counts)[:FG_GLOBAL_COLORS]
    global_palette = [tuple(np.clip(c,0,255).astype(np.uint8))
                      for c in km_g.cluster_centers_[top_idx]]

    global_covered = np.zeros((h,w), dtype=bool)
    px_idx = np.where(mask_b.ravel())[0]
    for cid in top_idx:
        global_covered.ravel()[px_idx[km_g.labels_ == cid]] = True

    # ── Phase 2: 局部调色板 (已排除 global_covered, 天然远离全局色)──
    fg_labels, n_fg, local_pal = _slic_merge_kmeans(
        img_rgb, mask_b, FG_SLIC_SIZE, FG_LOCAL_COLORS, FG_MERGE_D,
        exclude_mask=global_covered)

    # 整理输出: 全局色 + 局部色 (不需要重复匹配, exclude_mask已保证)
    fg_palettes = {}
    for rid in range(n_fg):
        cols = local_pal.get(rid, [])[:FG_LOCAL_COLORS]
        fg_palettes[rid] = {"local_colors": cols}
    return fg_labels, n_fg, fg_palettes, global_palette

# ═══════════════════════════════════════════════════════════
#  背景管线
# ═══════════════════════════════════════════════════════════

def segment_background(img_rgb, mask_b):
    """SLIC大区划分 → 合并 → 每区KMeans(k=BG_MAX_COLORS) → 背景调色板"""
    bg_labels, n_bg, bg_palettes = _slic_merge_kmeans(
        img_rgb, ~mask_b, BG_SLIC_SIZE, BG_MAX_COLORS, BG_MERGE_D)
    for rid in range(n_bg):
        cols = bg_palettes[rid]
        while len(cols) < BG_MAX_COLORS:
            cols.append(cols[-1] if cols else (128,128,128))
        bg_palettes[rid] = cols[:BG_MAX_COLORS]
    return bg_labels, n_bg, bg_palettes


# ═══════════════════════════════════════════════════════════
#  图像分析入口 — 扁平调色板 + 索引图
# ═══════════════════════════════════════════════════════════

def analyze_image(img_rgb, mask=None):
    """提取图片的核心颜色表示 — 去重调色板 + 全图索引

    内部流程:
      显著性检测 → FG/BG 区域分割 → 收集所有颜色 → 预去重 → idx_map

    Args:
        img_rgb: (H,W,3) uint8 RGB 图像 (已 resize 到目标分辨率)
        mask:    可选预计算显著性掩码 (H,W) bool, None 则自动检测

    Returns:
        palette: [(R,G,B), ...]  全图去重调色板, 按提取顺序排列
        idx_map: (H,W) uint8     全图索引图, 每个像素对应 palette 中的一种颜色
    """
    import cv2
    from core.region import detect_saliency

    h, w = img_rgb.shape[:2]

    # ── 显著性检测 ──
    if mask is None:
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        mask_b = detect_saliency(img_bgr)
        mask_small = cv2.resize(mask_b.astype(np.uint8), (w, h),
                                interpolation=cv2.INTER_NEAREST) > 0
    else:
        mask_small = mask

    # ── 前景分割 ──
    if not mask_small.any():
        # 无前景 → 整图视为背景
        bg_l, n_bg, bp = segment_background(img_rgb, mask_small)
        all_colors = []
        for rid in range(n_bg):
            all_colors.extend(bp.get(rid, []))
    else:
        fg_l, n_fg, fp, gp = segment_foreground(img_rgb, mask_small)
        bg_l, n_bg, bp = segment_background(img_rgb, mask_small)

        # ── 收集所有颜色, 按优先级排序 ──
        # 顺序: FG全局色(最重要) → FG局部色 → BG色
        # 跳过局部色为空的区域（该区域像素已被全局色完全覆盖）
        all_colors = [tuple(c) for c in gp]  # FG 全局色优先
        for rid in range(n_fg):
            cols = fp.get(rid, {}).get("local_colors", [])
            if cols:
                all_colors.extend(cols)
        for rid in range(n_bg):
            all_colors.extend(bp.get(rid, []))

    # ── 预去重: 合并跨区域相似色 ──
    palette = _pre_dedup(all_colors, PRE_DEDUP_THRESHOLD)

    if not palette:
        # 保底: 如果没有颜色, 返回灰色
        palette = [(128, 128, 128)]
        idx_map = np.zeros((h, w), dtype=np.uint8)
        return palette, idx_map

    # ── 逐像素最近邻匹配 → 索引图 ──
    pal_arr = np.array(palette, dtype=np.int16)
    px = img_rgb.astype(np.int16).reshape(-1, 3)
    dists = np.sum(np.abs(px[:, None, :] - pal_arr[None, :, :]), axis=2)
    idx_map = np.argmin(dists, axis=1).astype(np.uint8).reshape(h, w)

    return palette, idx_map

