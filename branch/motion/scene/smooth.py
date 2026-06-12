"""
三分量 rank 中值平滑 — scene 级时序优化
=========================================
职责：从 data/ 加载帧序列 → 全局调色板 → 三分量 rank 中值平滑

流程:
  1. 加载帧范围 [start, end] 的预处理数据
  2. 跨帧构建全局细色调色板 (FINE_BW) + 粗色调色板 (COARSE_BW)
  3. 三分量 rank 编码
  4. 运动感知: 检测振荡像素 → 三分量 rank 中值平滑
  5. 返回平滑后的粗簇图和数据结构，供 rebuild.py 使用

核心发现: 93.7% 的帧间粗簇 ID 变化是振荡而非真实运动。
"""
import numpy as np, os, sys
from sklearn.cluster import MeanShift as MS

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "..", "..", ".."))  # test/end/
sys.path.insert(0, os.path.join(BASE, "..", ".."))        # test/end/branch/

from motion.config import (
    W, H,
    SCENE_FINE_BW, SCENE_COARSE_BW, SCENE_OSC_THRESH,
)
from motion.preprocess import load_range


def _lum(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def build_global_palettes(frames_data, fine_bw=SCENE_FINE_BW, coarse_bw=SCENE_COARSE_BW):
    """
    从帧序列构建全局细色调色板和粗色调色板。

    Args:
        frames_data: load_range() 返回的列表，每个元素有 pal/idx
        fine_bw:     细色 MeanShift 带宽
        coarse_bw:   粗色 MeanShift 带宽

    Returns:
        fine_pal:    ndarray (K,3) uint8  按亮度排序的细色调色板
        coarse_pal:  ndarray (C,3) uint8  按亮度排序的粗色调色板
        fine_to_coarse: ndarray (K,)  细色索引 → 粗色索引
    """
    # ── 收集所有颜色 ──
    all_unique = set()
    for d in frames_data:
        for c in d["pal"]:
            all_unique.add(tuple(c))
    data_arr = np.array(list(all_unique), dtype=np.float32)

    # ── 细色 MeanShift ──
    ms = MS(bandwidth=fine_bw, bin_seeding=True, min_bin_freq=1, n_jobs=-1)
    labels = ms.fit_predict(data_arr)

    centers = {}
    for i, label in enumerate(labels):
        c = tuple(int(x) for x in data_arr[i])
        if label not in centers:
            centers[label] = (np.array(c, dtype=np.float32), 1)
        else:
            old_c, cnt = centers[label]
            centers[label] = ((old_c * cnt + np.array(c, dtype=np.float32)) / (cnt + 1), cnt + 1)

    fine_pal = np.array([np.round(centers[l][0]).astype(np.uint8)
                         for l in sorted(centers.keys())])
    fine_pal = fine_pal[np.argsort([_lum(c) for c in fine_pal])]

    # ── 粗色 MeanShift（对细色再做一次） ──
    ms_c = MS(bandwidth=coarse_bw, bin_seeding=True, min_bin_freq=1, n_jobs=-1)
    coarse_labels = ms_c.fit_predict(fine_pal.astype(np.float32))

    coarse_centers = {}
    for i, label in enumerate(coarse_labels):
        c = fine_pal[i]
        if label not in coarse_centers:
            coarse_centers[label] = (np.array(c, dtype=np.float32), 1)
        else:
            old_c, cnt = coarse_centers[label]
            coarse_centers[label] = ((old_c * cnt + np.array(c, dtype=np.float32)) / (cnt + 1), cnt + 1)

    coarse_pal = np.array([np.round(coarse_centers[l][0]).astype(np.uint8)
                           for l in sorted(coarse_centers.keys())])
    coarse_pal = coarse_pal[np.argsort([_lum(c) for c in coarse_pal])]

    # ── 细色 → 粗色 映射 ──
    coarse_arr = coarse_pal.astype(np.int16)
    fine_to_coarse = np.zeros(len(fine_pal), dtype=np.int32)
    for i in range(len(fine_pal)):
        dists = np.sum(np.abs(coarse_arr - fine_pal[i].astype(np.int16)), axis=1)
        fine_to_coarse[i] = int(np.argmin(dists))

    print(f"  细色: {len(fine_pal)}  粗色: {len(coarse_pal)}")
    return fine_pal, coarse_pal, fine_to_coarse


def encode_frames(frames_data, fine_pal, coarse_pal, fine_to_coarse):
    """
    将帧序列编码为细色索引和粗色簇图。

    Returns:
        frame_fine_idx: list of ndarray (H*W,)  每帧的全局细色索引
        frame_coarse:   ndarray (T, H, W)        每帧的粗色簇图
    """
    fine_pal_arr = fine_pal.astype(np.int16)
    frame_fine_idx = []
    frame_coarse = []

    for d in frames_data:
        lookup_fine = np.zeros(256, dtype=np.int32)
        for i, c in enumerate(d["pal"]):
            dists = np.sum(np.abs(fine_pal_arr - np.array(c, dtype=np.int16)), axis=1)
            lookup_fine[i] = int(np.argmin(dists))

        gidx = lookup_fine[d["idx"].ravel().astype(np.int32)]
        frame_fine_idx.append(gidx)

        coarse_id = fine_to_coarse[gidx]
        frame_coarse.append(coarse_id.reshape(H, W).astype(np.float32))

    return frame_fine_idx, np.stack(frame_coarse, axis=0)


def rank_median_smooth(coarse_cube, coarse_pal, osc_thresh=SCENE_OSC_THRESH):
    """
    三分量 rank 中值平滑。

    Args:
        coarse_cube: ndarray (T, H, W)  粗簇图序列
        coarse_pal:  ndarray (C, 3)     粗色调色板
        osc_thresh:  振荡比阈值

    Returns:
        smoothed:      ndarray (T, H, W)  平滑后粗簇图
        osc_mask:      ndarray (H, W)     振荡像素掩码
        osc_ratio:     ndarray (H, W)     振荡比
    """
    C = len(coarse_pal)
    T = coarse_cube.shape[0]

    # ── 计算振荡比 ──
    traj_i32 = coarse_cube.astype(np.int32)
    total_var = np.sum(np.abs(np.diff(traj_i32, axis=0)), axis=0).astype(np.float32)
    net_disp = np.abs(traj_i32[-1] - traj_i32[0]).astype(np.float32)
    osc_ratio = total_var / np.maximum(net_disp, 1.0)
    osc_mask = (osc_ratio > osc_thresh)
    print(f"  振荡={osc_mask.mean() * 100:.1f}%  运动={(~osc_mask).mean() * 100:.1f}%")

    # ── 粗色 → 三分量 rank 表 ──
    r_ord = np.argsort(coarse_pal[:, 0])
    g_ord = np.argsort(coarse_pal[:, 1])
    b_ord = np.argsort(coarse_pal[:, 2])
    rank_of = np.zeros((C, 3), dtype=np.float32)
    rank_of[r_ord, 0] = np.arange(C, dtype=np.float32)
    rank_of[g_ord, 1] = np.arange(C, dtype=np.float32)
    rank_of[b_ord, 2] = np.arange(C, dtype=np.float32)

    # ── 轨迹 → 三分量 ──
    cid = coarse_cube.astype(np.int32)
    traj_r = rank_of[cid]  # (T, H, W, 3)  原始 rank（只读）

    # ── 3 帧中值（每分量独立） — 写入独立数组，不修改 traj_r ──
    smoothed_rank = traj_r.copy()
    for i in range(1, T - 1):
        a, b, c = traj_r[i - 1], traj_r[i], traj_r[i + 1]
        mx = np.maximum(np.maximum(a, b), c)
        mn = np.minimum(np.minimum(a, b), c)
        med = a + b + c - mx - mn  # 3 帧中值

        # 只替换振荡像素（非振荡像素保留原始 rank）
        for ch in range(3):
            smoothed_rank[i, :, :, ch] = np.where(
                osc_mask, med[:, :, ch], traj_r[i, :, :, ch])

    # ── 中值 rank → 最近粗簇 ──
    smoothed = coarse_cube.copy().astype(np.float32)
    for i in range(T):
        mr = smoothed_rank[i].astype(np.int16)  # (H, W, 3)
        dists = np.sum(np.abs(mr[:, :, None, :] - rank_of.astype(np.int16)[None, None, :, :]),
                       axis=3)
        best = np.argmin(dists, axis=2)
        smoothed[i] = np.where(osc_mask, best.astype(np.float32), coarse_cube[i])

    return smoothed, osc_mask, osc_ratio


def smooth_sequence(start=1, end=60,
                    fine_bw=SCENE_FINE_BW, coarse_bw=SCENE_COARSE_BW, osc_thresh=SCENE_OSC_THRESH):
    """
    完整平滑流程：加载 → 构建调色板 → 编码 → 平滑。

    Returns:
        result: {
            "start": int, "end": int,
            "fine_pal": ndarray, "coarse_pal": ndarray,
            "fine_to_coarse": ndarray,
            "orig_coarse": ndarray (T, H, W),
            "smoothed_coarse": ndarray (T, H, W),
            "osc_mask": ndarray (H, W),
            "frame_fine_idx": list of ndarray,
            "frames_data": list of dict,
        }
    """
    n_frames = end - start + 1
    print(f"scene 平滑: {start}~{end} ({n_frames} 帧)")

    # 1. 加载预处理数据
    frames_data = load_range(start, end)
    print(f"  加载 {len(frames_data)} 帧")

    # 2. 构建全局调色板
    print("构建调色板...")
    fine_pal, coarse_pal, fine_to_coarse = build_global_palettes(
        frames_data, fine_bw, coarse_bw)

    # 3. 编码帧
    print("编码帧...")
    frame_fine_idx, coarse_cube = encode_frames(
        frames_data, fine_pal, coarse_pal, fine_to_coarse)

    # 4. 平滑
    print("三分量 rank 中值平滑...")
    smoothed, osc_mask, osc_ratio = rank_median_smooth(
        coarse_cube, coarse_pal, osc_thresh)

    return {
        "start": start,
        "end": end,
        "fine_pal": fine_pal,
        "coarse_pal": coarse_pal,
        "fine_to_coarse": fine_to_coarse,
        "orig_coarse": coarse_cube,
        "smoothed_coarse": smoothed,
        "osc_mask": osc_mask,
        "osc_ratio": osc_ratio,
        "frame_fine_idx": frame_fine_idx,
        "frames_data": frames_data,
    }
