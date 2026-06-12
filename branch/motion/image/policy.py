"""
运动决策引擎 — image 级帧描述
==============================
职责：粗簇构建 + 4 规则流式决策 (KF/Delta/Skip)

核心流程：
  每帧 → core.color.analyze_image → MeanShift 粗簇 → 按亮度排序
  → 逐帧 4 规则决策 → 决策队列

4 条决策规则:
  1. gap ≥ IMAGE_STREAM_MAX_GAP  → 强制 KF
  2. gap ≥ IMAGE_STREAM_MIN_GAP + (想KF或有pending) → 还账 KF
  3. 想KF但gap不足 → Skip（记pending）
  4. 否则 → Delta

对外接口:
  process_streaming(queue_data, start, end) → queue
    输入: 预处理队列，帧范围
    输出: 决策队列 [{n, type, reason, kf_cost, delta_cost, changed_pixels, gap, ...}]

  encode_kf(palette, idx_map, bandwidth, rare_pct) → (palette, groups, i2g, kf_cost, gmap)
    将 core 调色板+索引图编码为关键帧格式

  project_groupmap_from_palette_and_idx(pal, idx_map, frozen_pal, frozen_i2g) → gmap
    用冻结调色板将 core 输出投影到粗簇空间
"""
import numpy as np, struct, zlib
from collections import defaultdict
from sklearn.cluster import MeanShift as MS
from motion.config import (
    W, H,
    IMAGE_KF_THRESHOLD_FACTOR,
    IMAGE_STREAM_MIN_GAP, IMAGE_STREAM_MAX_GAP,
    IMAGE_MS_BANDWIDTH, IMAGE_MS_RARE_PCT,
)


# ═══════════════════════════════════════════════════════════
#  颜色工具
# ═══════════════════════════════════════════════════════════

def _lum(c):
    """亮度 (Y = 0.299R + 0.587G + 0.114B)"""
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


# ═══════════════════════════════════════════════════════════
#  关键帧编码（含 MeanShift 粗簇）
# ═══════════════════════════════════════════════════════════

def encode_kf(palette, idx_map, bandwidth=IMAGE_MS_BANDWIDTH, rare_pct=IMAGE_MS_RARE_PCT):
    """
    将 core 输出的调色板+索引图编码为关键帧格式。

    内部流程:
      core 调色板 → 频率统计 → 保护集 → MeanShift 粗簇
      → 按亮度重排 → 估算 KF 体积 → 粗簇图

    Args:
        palette:  [(R,G,B), ...]  core 输出调色板
        idx_map:  (H,W) uint8     core 输出索引图
        bandwidth: MeanShift 带宽
        rare_pct:  保护色百分比

    Returns:
        palette:  [(R,G,B), ...]  按粗簇(组)排列的调色板
        groups:   {group_id: [pal_idx, ...]}  粗簇分组
        i2g:      ndarray(256)    pal_idx → group_id
        kf_cost:  关键帧估算体积 (bytes)
        gmap:     (H,W) int16     当前帧粗簇图
    """
    # ── 统计每色频率 ──
    cnt_arr = np.bincount(idx_map.ravel(), minlength=len(palette))
    cnt = {tuple(palette[i]): int(cnt_arr[i]) for i in range(len(palette))}

    # ── 构建保护集（稀有 + 高频） ──
    counted = sorted(palette, key=lambda c: cnt[tuple(c)])
    n = len(counted)
    protect_n = max(1, int(n * rare_pct / 100))
    protected = set()
    for i in range(min(protect_n, n)):
        protected.add(tuple(counted[i]))       # 稀有
    for i in range(max(0, n - protect_n), n):
        protected.add(tuple(counted[i]))       # 高频

    # ── MeanShift 分组 ──
    data = np.array(palette, dtype=np.float32)
    ms = MS(bandwidth=bandwidth, bin_seeding=True, min_bin_freq=1)
    labels = ms.fit_predict(data)

    raw_groups = defaultdict(list)
    for color, label in zip(palette, labels):
        raw_groups[int(label)].append(tuple(color))

    # ── 按亮度排序 → palette + groups ──
    def _group_lum(cols):
        return np.mean([_lum(c) for c in cols])

    group_order = sorted(raw_groups.keys(), key=lambda g: _group_lum(raw_groups[g]))

    out_palette, color_to_idx, groups = [], {}, {}
    for new_gid, g in enumerate(group_order):
        cols = raw_groups[g]
        prot = sorted(set(cols) & protected)
        merg = sorted(set(cols) - protected)
        group_colors = list(prot)
        if merg:
            rep = max(merg, key=lambda c: cnt[c])
            if rep not in group_colors:
                group_colors.append(rep)
        group_colors.sort(key=_lum)

        group_entries = []
        for c in group_colors:
            if c not in color_to_idx and len(out_palette) < 256:
                idx = len(out_palette)
                color_to_idx[c] = idx
                out_palette.append(c)
                group_entries.append(idx)
        if merg:
            rep = max(merg, key=lambda c: cnt[c])
            rep_idx = color_to_idx[rep]
            for c in merg:
                if c not in color_to_idx:
                    color_to_idx[c] = rep_idx
        if group_entries:
            groups[new_gid] = group_entries
        if len(out_palette) >= 256:
            break

    # ── 构建查表 + 粗簇图 + 估算体积 ──
    i2g = np.full(256, -1, dtype=np.int16)
    for g, entries_g in groups.items():
        for e in entries_g:
            i2g[e] = g

    # 用新 palette 逐像素最近邻 → 索引图
    pa = np.array(out_palette, dtype=np.int16)
    px_img = None  # lazy: 需要时传入
    # 从 idx_map 反查原始 RGB？这里直接用 idx_map 映射到新 palette
    # 需要原始 RGB 来做最近邻 —— 但我们从预处理数据得不到原始 RGB

    # 实际上，我们用 idx_map 映射到旧调色板，然后找新调色板的最近邻
    old_pa = np.array(palette, dtype=np.int16)
    new_pa = np.array(out_palette, dtype=np.int16)
    # 构建旧→新映射
    lookup = np.zeros(256, dtype=np.int32)
    for i in range(len(palette)):
        dists = np.sum(np.abs(new_pa.astype(np.int16) - old_pa[i].astype(np.int16)), axis=1)
        lookup[i] = int(np.argmin(dists))
    new_idx_map = lookup[idx_map.ravel().astype(np.int32)].reshape(H, W).astype(np.uint8)

    # 估算 KF 体积（调色板+索引图 zlib）
    buf = bytearray()
    buf.extend(struct.pack("<B", len(out_palette)))
    for c in out_palette:
        buf.extend(struct.pack("BBB", *c))
    comp = zlib.compress(bytes(new_idx_map.tobytes()), 9)
    kf_cost = len(buf) + 4 + len(comp)  # 4 bytes for comp size

    # 粗簇图
    gmap = i2g[new_idx_map.ravel()].reshape(H, W).astype(np.int16)

    return out_palette, groups, i2g, kf_cost, gmap


# ═══════════════════════════════════════════════════════════
#  粗簇投影
# ═══════════════════════════════════════════════════════════

def project_groupmap(rgb, palette, i2g):
    """RGB 图像 → 粗簇图（用冻结调色板投影）"""
    pa = np.array(palette, dtype=np.int16)
    px = rgb.astype(np.int16).reshape(-1, 3)
    dists = np.sum(np.abs(px[:, None, :] - pa[None, :, :]), axis=2)
    return i2g[np.argmin(dists, axis=1).astype(np.uint8)].reshape(H, W)


# ═══════════════════════════════════════════════════════════
#  流式决策引擎
# ═══════════════════════════════════════════════════════════

def process_streaming(queue_data, start, end,
                      bandwidth=IMAGE_MS_BANDWIDTH, rare_pct=IMAGE_MS_RARE_PCT):
    """
    分析帧序列 → 决策队列 (KF / Delta / Skip)

    Args:
        queue_data: list of dict, 每帧的预处理数据:
            [{"pal": [...], "idx": ndarray, "n": int}, ...]
            按帧号顺序排列
        start: 起始帧号
        end:   结束帧号
        bandwidth: MeanShift 带宽
        rare_pct:  保护色百分比

    Returns:
        queue: [{
            "n": int, "type": "kf"|"delta"|"skip",
            "reason": str,
            "kf_meta": {...},  KF编码结果（KF帧时）
            "delta_cost": int,  delta估算体积
            "changed_pixels": int,
            "gap": int,
        }, ...]
    """
    queue = []

    # ── 第1帧: 关键帧（无参考帧）──
    d0 = queue_data[0]
    pal, groups, i2g, kf_cost, gmap = encode_kf(d0["pal"], d0["idx"], bandwidth, rare_pct)
    queue.append({
        "n": start, "type": "kf", "reason": "initial",
        "kf_meta": {"palette": pal, "groups": groups, "i2g": i2g, "gmap": gmap},
        "kf_cost": kf_cost, "delta_cost": 0, "changed_pixels": 0, "gap": 0,
    })
    frozen_pal, frozen_i2g, prev = pal, i2g, gmap
    gap = 0
    pending = False

    # ── 第2~N帧: 逐帧决策 ──
    for idx in range(1, len(queue_data)):
        n = start + idx
        gap += 1
        d = queue_data[idx]

        # 用冻结调色板投影到粗簇
        cur = project_groupmap_from_palette_and_idx(
            d["pal"], d["idx"], frozen_pal, frozen_i2g)

        # 估算 delta 体积
        diff = cur.astype(np.int16) - prev.astype(np.int16)
        changed_px = int((diff != 0).sum())
        delta_cost = 4 if changed_px == 0 else len(zlib.compress(diff.tobytes(), 9))

        wants_kf = delta_cost > kf_cost * IMAGE_KF_THRESHOLD_FACTOR

        # 规则1: 最大窗口 → 强制 KF
        if gap >= IMAGE_STREAM_MAX_GAP:
            pal, groups, i2g, kf_cost, gmap = encode_kf(d["pal"], d["idx"], bandwidth, rare_pct)
            frozen_pal, frozen_i2g = pal, i2g
            queue.append({
                "n": n, "type": "kf", "reason": "max_gap",
                "kf_meta": {"palette": pal, "groups": groups, "i2g": i2g, "gmap": gmap},
                "kf_cost": kf_cost, "delta_cost": delta_cost,
                "changed_pixels": changed_px, "gap": gap,
            })
            gap, pending = 0, False
            prev = gmap

        # 规则2: 最小窗口 + (想KF或有pending) → 还账 KF
        elif gap >= IMAGE_STREAM_MIN_GAP and (wants_kf or pending):
            pal, groups, i2g, kf_cost, gmap = encode_kf(d["pal"], d["idx"], bandwidth, rare_pct)
            frozen_pal, frozen_i2g = pal, i2g
            queue.append({
                "n": n, "type": "kf",
                "reason": "repay" if pending else "auto",
                "kf_meta": {"palette": pal, "groups": groups, "i2g": i2g, "gmap": gmap},
                "kf_cost": kf_cost, "delta_cost": delta_cost,
                "changed_pixels": changed_px, "gap": gap,
            })
            gap, pending = 0, False
            prev = gmap

        # 规则3: 想KF但窗口不够 → 欠着，发 Skip
        elif wants_kf:
            pending = True
            queue.append({
                "n": n, "type": "skip", "reason": "pending_kf",
                "kf_cost": kf_cost, "delta_cost": delta_cost,
                "changed_pixels": changed_px, "gap": gap,
            })

        # 规则4: 正常 Delta
        else:
            queue.append({
                "n": n, "type": "delta", "reason": "normal",
                "kf_cost": kf_cost, "delta_cost": delta_cost,
                "changed_pixels": changed_px, "gap": gap,
            })
            prev = cur

    return queue


def project_groupmap_from_palette_and_idx(pal, idx_map, frozen_pal, frozen_i2g):
    """
    将 core 输出 (pal, idx_map) 投影到冻结的调色板空间 → 粗簇图

    等价于 project_groupmap(rgb, ...)，但不需要原始 RGB。
    """
    old_pa = np.array(pal, dtype=np.int16)
    new_pa = np.array(frozen_pal, dtype=np.int16)

    # 旧调色板 → 冻结调色板 的最近邻
    lookup = np.zeros(256, dtype=np.int32)
    for i in range(len(pal)):
        dists = np.sum(np.abs(new_pa - old_pa[i]), axis=1)
        lookup[i] = int(np.argmin(dists))

    new_idx = lookup[idx_map.ravel().astype(np.int32)]
    return frozen_i2g[new_idx].reshape(H, W).astype(np.int16)
