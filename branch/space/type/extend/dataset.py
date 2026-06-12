"""
extend 数据集: 粗色 rank → 细色 rank
======================================
流程:
  1. input/ 帧 → core 管线 → (pal, idx)
  2. 两层 MeanShift: FINE_BW=5 聚细色, COARSE_BW=15 聚粗色
  3. 粗色 rank = 输入 x, 细色 rank = 目标 y
  4. x, y → space/dataset/

使用前:
  1. 将帧图片放入 input/
  2. 运行: python dataset.py
"""
import cv2, numpy as np, os, sys, glob
from sklearn.cluster import MeanShift

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "..", "..", "..", ".."))  # test/end/
sys.path.insert(0, os.path.join(BASE, "..", "..", ".."))        # test/end/branch/

from config import TARGET
from core.color import analyze_image

SPACE_DATASET_DIR = os.path.join(BASE, "..", "..", "dataset")
INPUT_DIR = os.path.join(BASE, "input")
H, W = 180, 320
FINE_BW = 5
COARSE_BW = 15


def _lum(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def pad_palette(pal):
    arr = np.zeros((256, 3), dtype=np.uint8)
    n = min(len(pal), 256)
    arr[:n] = np.array(pal[:n], dtype=np.uint8)
    return arr


def main():
    files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.png")))
    if not files:
        print(f"input 目录为空: {INPUT_DIR}")
        return
    print(f"来源: {INPUT_DIR}/ ({len(files)} 帧)")

    # ── 1. 收集所有帧的 core 输出 ──
    all_palettes, all_idx_maps = [], []
    for fp in files:
        img = cv2.imread(fp)
        img_small = cv2.resize(img, (W, H))
        img_rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)
        pal, idx = analyze_image(img_rgb)
        all_palettes.append(pal)
        all_idx_maps.append(idx)
    print(f"  core 管线完成: {len(all_palettes)} 帧")

    # ── 2. 收集所有颜色 → 细色 MeanShift ──
    all_colors = set()
    for pal in all_palettes:
        for c in pal:
            all_colors.add(tuple(c))
    print(f"  收集到 {len(all_colors)} 种唯一色")

    data = np.array(list(all_colors), dtype=np.float32)
    ms = MeanShift(bandwidth=FINE_BW, bin_seeding=True, min_bin_freq=1, n_jobs=-1)
    labels = ms.fit_predict(data)
    centers = {}
    for i, label in enumerate(labels):
        c = tuple(int(x) for x in data[i])
        if label not in centers:
            centers[label] = (np.array(c, dtype=np.float32), 1)
        else:
            old_c, cnt = centers[label]
            centers[label] = ((old_c * cnt + np.array(c, dtype=np.float32)) / (cnt + 1), cnt + 1)
    fine_pal = np.array([np.round(centers[l][0]).astype(np.uint8) for l in sorted(centers.keys())])
    fine_pal = fine_pal[np.argsort([_lum(c) for c in fine_pal])]
    K = len(fine_pal)
    print(f"  细色调色板: {K} 色")

    # ── 3. 对细色再做 MeanShift → 粗色 ──
    ms_coarse = MeanShift(bandwidth=COARSE_BW, bin_seeding=True, min_bin_freq=1, n_jobs=-1)
    coarse_labels = ms_coarse.fit_predict(fine_pal.astype(np.float32))
    coarse_centers = {}
    for i, label in enumerate(coarse_labels):
        c = fine_pal[i]
        if label not in coarse_centers:
            coarse_centers[label] = (np.array(c, dtype=np.float32), 1)
        else:
            old_c, cnt = coarse_centers[label]
            coarse_centers[label] = ((old_c * cnt + np.array(c, dtype=np.float32)) / (cnt + 1), cnt + 1)
    coarse_pal = np.array([np.round(coarse_centers[l][0]).astype(np.uint8) for l in sorted(coarse_centers.keys())])
    coarse_pal = coarse_pal[np.argsort([_lum(c) for c in coarse_pal])]
    C = len(coarse_pal)
    print(f"  粗色调色板: {C} 色")

    # ── 先保存调色板，再编码 rank ──
    os.makedirs(SPACE_DATASET_DIR, exist_ok=True)
    np.save(os.path.join(SPACE_DATASET_DIR, "fine_palette.npy"), fine_pal)
    np.save(os.path.join(SPACE_DATASET_DIR, "coarse_palette.npy"), coarse_pal)
    print(f"  调色板已保存: fine({K}) + coarse({C})")

    # ── 4. 三分量 rank 编码（粗色 + 细色） ──
    # 粗色 rank
    coarse_oR = np.argsort(coarse_pal[:, 0])
    coarse_oG = np.argsort(coarse_pal[:, 1])
    coarse_oB = np.argsort(coarse_pal[:, 2])
    coarse_rank_R = np.zeros(C, dtype=np.uint16); coarse_rank_G = np.zeros(C, dtype=np.uint16); coarse_rank_B = np.zeros(C, dtype=np.uint16)
    for p, i in enumerate(coarse_oR): coarse_rank_R[i] = p
    for p, i in enumerate(coarse_oG): coarse_rank_G[i] = p
    for p, i in enumerate(coarse_oB): coarse_rank_B[i] = p

    # 细色 rank
    fine_oR = np.argsort(fine_pal[:, 0])
    fine_oG = np.argsort(fine_pal[:, 1])
    fine_oB = np.argsort(fine_pal[:, 2])
    fine_rank_R = np.zeros(K, dtype=np.uint16); fine_rank_G = np.zeros(K, dtype=np.uint16); fine_rank_B = np.zeros(K, dtype=np.uint16)
    for p, i in enumerate(fine_oR): fine_rank_R[i] = p
    for p, i in enumerate(fine_oG): fine_rank_G[i] = p
    for p, i in enumerate(fine_oB): fine_rank_B[i] = p

    # 细色 → 最近粗色
    coarse_arr = coarse_pal.astype(np.int16)
    fine_to_coarse = np.zeros(K, dtype=np.int32)
    for i in range(K):
        dists = np.sum(np.abs(coarse_arr - fine_pal[i].astype(np.int16)), axis=1)
        fine_to_coarse[i] = int(np.argmin(dists))

    # 归一化映射表
    coarse_norm = max(C - 1, 1)
    fine_norm = max(K - 1, 1)
    coarse_R_map = (coarse_rank_R[fine_to_coarse].astype(np.float32) / coarse_norm)
    coarse_G_map = (coarse_rank_G[fine_to_coarse].astype(np.float32) / coarse_norm)
    coarse_B_map = (coarse_rank_B[fine_to_coarse].astype(np.float32) / coarse_norm)
    fine_R_map = fine_rank_R.astype(np.float32) / fine_norm
    fine_G_map = fine_rank_G.astype(np.float32) / fine_norm
    fine_B_map = fine_rank_B.astype(np.float32) / fine_norm

    # ── 5. 编码每帧 → space/dataset/ ──
    for i, (pal, idx_map) in enumerate(zip(all_palettes, all_idx_maps)):
        # 将 pal（元组列表）转为 numpy，避免 .astype 报错
        pal_arr = np.array(pal, dtype=np.uint8)
        n = min(len(pal), 256)
        lookup = np.zeros(n, dtype=np.uint16)
        for j in range(n):
            dists = np.sum(np.abs(fine_pal.astype(np.int16) - pal_arr[j].astype(np.int16)), axis=1)
            lookup[j] = int(np.argmin(dists))
        gidx = lookup[idx_map.ravel().astype(np.int32)]

        x = np.stack([coarse_R_map[gidx], coarse_G_map[gidx], coarse_B_map[gidx]], 0).astype(np.float32)
        y = np.stack([fine_R_map[gidx], fine_G_map[gidx], fine_B_map[gidx]], 0).astype(np.float32)
        x = x.reshape(3, H, W)
        y = y.reshape(3, H, W)

        np.savez_compressed(os.path.join(SPACE_DATASET_DIR, f"extend_{i:04d}.npz"), x=x, y=y)

    print(f"  编码完成: {len(all_palettes)} 帧 → {SPACE_DATASET_DIR}/")


if __name__ == "__main__":
    main()
