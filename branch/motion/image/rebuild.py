"""
图像重建 — image 级帧还原
==========================
职责：将 policy.py 产出的决策队列解码 → BFS 重建 → 对比评估

流程:
  决策队列 → KF解码 → Delta BFS → 重建帧序列 → PSNR/压缩率分析
"""
import cv2, numpy as np, os, sys, zlib
from collections import deque

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "..", "..", ".."))  # test/end/
sys.path.insert(0, os.path.join(BASE, "..", ".."))        # test/end/branch/

from motion.config import W, H
from motion.preprocess import load_frame_data


def l1(a, b):
    return abs(int(a[0]) - int(b[0])) + abs(int(a[1]) - int(b[1])) + abs(int(a[2]) - int(b[2]))


# ═══════════════════════════════════════════════════════════
#  关键帧解码
# ═══════════════════════════════════════════════════════════

def rebuild_keyframe(palette, idx_map):
    """调色板 + 索引图 → RGB 帧"""
    idx = np.clip(idx_map.ravel(), 0, len(palette) - 1)
    return np.array([palette[i] for i in idx], dtype=np.uint8).reshape(H, W, 3)


# ═══════════════════════════════════════════════════════════
#  BFS 重建（用于 delta 帧）
# ═══════════════════════════════════════════════════════════

def bfs_reconstruct(prev_recon, prev_group, curr_group, change_map,
                    group_to_colors, palette):
    """
    BFS 从邻居传播颜色到组变化区域。

    Args:
        prev_recon:   (H,W,3) uint8  前一帧重建 RGB
        prev_group:   (H,W) int16    前一帧粗簇图
        curr_group:   (H,W) int16    当前帧粗簇图
        change_map:   (H,W) bool     变化像素掩码
        group_to_colors: {group_id: [(rgb_tuple, idx), ...]}
        palette:      [(R,G,B), ...]

    Returns:
        recon: (H,W,3) uint8  重建当前帧 RGB
    """
    recon = prev_recon.copy().astype(np.int16)
    filled = ~change_map.copy()
    q = deque()
    enqueued = np.zeros((H, W), dtype=bool)

    change_y, change_x = np.where(change_map)
    for y, x in zip(change_y, change_x):
        for ny, nx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
            if 0 <= ny < H and 0 <= nx < W and filled[ny, nx]:
                q.append((y, x))
                enqueued[y, x] = True
                break

    while q:
        y, x = q.popleft()
        if filled[y, x]:
            continue
        g = int(curr_group[y, x])
        colors = group_to_colors.get(g, [(tuple(palette[0]), 0)])
        if len(colors) == 1:
            recon[y, x] = colors[0][0]
        else:
            nc = []
            for ny, nx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if 0 <= ny < H and 0 <= nx < W and filled[ny, nx]:
                    nc.append(tuple(recon[ny, nx]))
            if not nc:
                recon[y, x] = colors[0][0]
            else:
                best = min(colors, key=lambda fc: sum(l1(fc[0], c) for c in nc))
                recon[y, x] = best[0]
        filled[y, x] = True
        for ny, nx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
            if 0 <= ny < H and 0 <= nx < W and change_map[ny, nx] \
               and not filled[ny, nx] and not enqueued[ny, nx]:
                q.append((ny, nx))
                enqueued[ny, nx] = True

    return np.clip(recon, 0, 255).astype(np.uint8)


# ═══════════════════════════════════════════════════════════
#  完整重建流程
# ═══════════════════════════════════════════════════════════

def rebuild_sequence(queue, start, end):
    """
    将决策队列解码为帧序列。

    Args:
        queue: policy.process_streaming() 的决策队列
        start: 起始帧号
        end:   结束帧号

    Returns:
        frames:     [(fn, rgb), ...]  重建帧序列
        metrics:    {total_kf, total_delta, total_bytes, psnr_list, ...}
    """
    queue_by_n = {e["n"]: e for e in queue}

    frozen_palette = None
    frozen_groups = None
    frozen_idx_to_group = None
    frozen_group_to_colors = None
    prev_recon_rgb = None
    prev_group = None

    recon_frames = []
    total_bytes = 0
    n_kf = 0
    n_delta = 0
    n_skip = 0

    psnr_list = []
    orig_frames = []  # 保存原始 RGB 用于 PSNR 计算

    for n in range(start, end + 1):
        entry = queue_by_n.get(n)
        # 加载原始帧用于投影
        d = load_frame_data(n)
        if d is None:
            continue

        if entry is None or entry["type"] == "kf":
            meta = entry.get("kf_meta") if entry else None

            # KF 帧: 直接用 core 原始输出重建（保留细色精度）
            core_pal, core_idx = d["pal"], d["idx"]
            kf_rgb = rebuild_keyframe(core_pal, core_idx)
            prev_recon_rgb = kf_rgb

            # 更新冻结调色板（用于后续 delta 投影）
            if meta:
                frozen_palette = meta["palette"]
                frozen_groups = meta["groups"]
                frozen_idx_to_group = meta["i2g"]
                frozen_group_to_colors = {}
                for g, entries_g in frozen_groups.items():
                    frozen_group_to_colors[g] = [(frozen_palette[idx], idx)
                                                 for idx in entries_g]
                prev_group = meta["gmap"]
                total_bytes += entry.get("kf_cost", 0)
            else:
                # 无 meta 时（理论上不会发生），自己编码
                pal, i2g, gmap = _encode_on_the_fly(core_pal, core_idx)
                frozen_palette = pal
                frozen_idx_to_group = i2g
                frozen_group_to_colors = {}
                for g in range(int(i2g.max()) + 1):
                    indices = np.where(i2g == g)[0]
                    frozen_group_to_colors[int(g)] = [(frozen_palette[idx], idx)
                                                      for idx in indices]
                prev_group = gmap

            recon_frames.append((n, kf_rgb))
            n_kf += 1

        elif entry["type"] == "delta":
            if prev_recon_rgb is None or prev_group is None:
                recon_frames.append((n, np.zeros((H, W, 3), dtype=np.uint8)))
                continue

            # 解码 delta: 从预处理数据投影到冻结粗簇
            cur_group = _project_to_frozen(d["pal"], d["idx"],
                                           frozen_palette, frozen_idx_to_group)
            diff = cur_group.astype(np.int16) - prev_group.astype(np.int16)
            change_map = (diff != 0)

            if change_map.any():
                recon_rgb = bfs_reconstruct(
                    prev_recon_rgb, prev_group, cur_group, change_map,
                    frozen_group_to_colors, frozen_palette)
            else:
                recon_rgb = prev_recon_rgb

            recon_frames.append((n, recon_rgb))
            total_bytes += entry.get("delta_cost", 0)
            n_delta += 1
            prev_recon_rgb = recon_rgb
            prev_group = cur_group

        else:  # skip
            recon_frames.append((n, prev_recon_rgb))
            n_skip += 1

    return recon_frames, {
        "n_kf": n_kf,
        "n_delta": n_delta,
        "n_skip": n_skip,
        "total_bytes": total_bytes,
    }


# ═══════════════════════════════════════════════════════════
#  内部工具
# ═══════════════════════════════════════════════════════════

def _encode_on_the_fly(pal, idx_map):
    """简易版 encode_kf（当决策队列没有 kf_meta 时的回退）"""
    from motion.image.policy import encode_kf
    return encode_kf(pal, idx_map)[:3]  # palette, i2g, gmap


def _project_to_frozen(pal, idx_map, frozen_pal, frozen_i2g):
    """core 输出 → 冻结调色板粗簇图"""
    old_pa = np.array(pal, dtype=np.int16)
    new_pa = np.array(frozen_pal, dtype=np.int16)
    lookup = np.zeros(256, dtype=np.int32)
    for i in range(len(pal)):
        dists = np.sum(np.abs(new_pa - old_pa[i]), axis=1)
        lookup[i] = int(np.argmin(dists))
    new_idx = lookup[idx_map.ravel().astype(np.int32)]
    return frozen_i2g[new_idx].reshape(H, W).astype(np.int16)


def _idxmap_from_gmap(gmap, palette, i2g):
    """粗簇图 → 索引图（用于 rebuild_keyframe）"""
    # 每个粗簇取第一个细色的索引
    g_to_pal = {}
    for idx, g in enumerate(i2g):
        if g >= 0:
            g_to_pal[int(g)] = idx
    idx_map = np.zeros((H, W), dtype=np.uint8)
    for g in range(int(i2g.max()) + 1):
        if g in g_to_pal:
            idx_map[gmap == g] = g_to_pal[g]
    return idx_map


# ═══════════════════════════════════════════════════════════
#  PSNR / 评估
# ═══════════════════════════════════════════════════════════

def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 20 * np.log10(255 / max(np.sqrt(mse), 1e-10))


def evaluate(orig_frames, recon_frames):
    """计算 PSNR 序列和平均 PSNR"""
    psnr_list = []
    for (fn_o, orig), (fn_r, recon) in zip(orig_frames, recon_frames):
        psnr_list.append((fn_o, psnr(orig, recon)))
    avg_psnr = np.mean([p for _, p in psnr_list])
    return psnr_list, avg_psnr
