"""
refine 数据集: 原图 rank → 线稿 rank
======================================
流程:
  1. input/ 图片 → Anime2Sketch 线稿
  2. 收集所有原始像素 → MeanShift(B=5) → 全局调色板
  3. 对全局调色板做三分量 rank 编码（双射: 一个坐标↔一个颜色）
  4. 对输入图像每个像素: 最近邻(全局调色板) → rank 坐标 → x
  5. 对线稿每个像素: 最近邻(全局调色板) → rank 坐标 → y
  6. x, y → space/dataset/

核心逻辑: 图像 → core管线(pal+idx) → 全局调色板 → rank 坐标。
"""
import cv2, numpy as np, os, sys, importlib.util

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "..", "..", "..", ".."))  # test/end/
sys.path.insert(0, os.path.join(BASE, "..", "..", ".."))        # test/end/branch/

from config import TARGET
from core.color import analyze_image
from sklearn.cluster import MeanShift

SPACE_DATASET_DIR = os.path.join(BASE, "..", "..", "dataset")
INPUT_DIR = os.path.join(BASE, "input")
H, W = 180, 320
BANDWIDTH = 5


def _lum(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


# ═══════════════════════════════════════════════════════════
#  Anime2Sketch 懒加载
# ═══════════════════════════════════════════════════════════

A2S_DIR = os.path.join(BASE, "model", "Anime2Sketch")
_a2s_data = _a2s_model = None
_a2s_device = None


def _load_a2s():
    global _a2s_data, _a2s_model, _a2s_device
    if _a2s_model is not None:
        return
    import torch
    spec_d = importlib.util.spec_from_file_location(
        "a2s_d", os.path.join(A2S_DIR, "data.py"))
    spec_m = importlib.util.spec_from_file_location(
        "a2s_m", os.path.join(A2S_DIR, "model.py"))
    _a2s_data = importlib.util.module_from_spec(spec_d)
    m_mod = importlib.util.module_from_spec(spec_m)
    spec_d.loader.exec_module(_a2s_data)
    spec_m.loader.exec_module(m_mod)
    old = os.getcwd()
    os.chdir(A2S_DIR)
    _a2s_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _a2s_model = m_mod.create_model("default").to(_a2s_device)
    _a2s_model.eval()
    os.chdir(old)


def get_lineart(img_bgr):
    """Anime2Sketch → 灰度线稿 (320×180)"""
    import torch
    _load_a2s()
    tmp = os.path.join(BASE, "__tmp.png")
    cv2.imwrite(tmp, cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    tensor, _ = _a2s_data.read_img_path(tmp, 512)
    tensor = tensor.to(_a2s_device)
    with torch.no_grad():
        out = _a2s_model(tensor)
    os.remove(tmp)
    line = _a2s_data.tensor_to_img(out)
    line_gray = cv2.cvtColor(line, cv2.COLOR_RGB2GRAY)
    return cv2.resize(line_gray, TARGET, interpolation=cv2.INTER_AREA)


# ═══════════════════════════════════════════════════════════
#  全局调色板构建
# ═══════════════════════════════════════════════════════════

def build_global_palette(images_rgb_list):
    """从 RGB 图像列表收集所有像素 → MeanShift → 全局调色板"""
    all_colors = set()
    for img_rgb in images_rgb_list:
        pal, _ = analyze_image(img_rgb)
        for c in pal:
            all_colors.add(tuple(c))

    data = np.array(list(all_colors), dtype=np.float32)
    ms = MeanShift(bandwidth=BANDWIDTH, bin_seeding=True, min_bin_freq=1, n_jobs=-1)
    labels = ms.fit_predict(data)

    centers = {}
    for i, label in enumerate(labels):
        c = tuple(int(x) for x in data[i])
        if label not in centers:
            centers[label] = (np.array(c, dtype=np.float32), 1)
        else:
            old_c, cnt = centers[label]
            centers[label] = ((old_c * cnt + np.array(c, dtype=np.float32)) / (cnt + 1), cnt + 1)
    pal = np.array([np.round(centers[l][0]).astype(np.uint8) for l in sorted(centers.keys())])
    pal = pal[np.argsort([_lum(c) for c in pal])]
    return pal


def build_rank_table(pal):
    """调色板 → 三分量 rank 编码表（双射）"""
    K = len(pal)
    oR, oG, oB = [np.argsort(pal[:, i]) for i in range(3)]
    rank_R = np.zeros(K, dtype=np.uint16)
    rank_G = np.zeros(K, dtype=np.uint16)
    rank_B = np.zeros(K, dtype=np.uint16)
    for p, i in enumerate(oR):
        rank_R[i] = p
    for p, i in enumerate(oG):
        rank_G[i] = p
    for p, i in enumerate(oB):
        rank_B[i] = p
    return rank_R, rank_G, rank_B, max(K - 1, 1)


def pipeline_to_rank(img_rgb, global_pal, rank_R, rank_G, rank_B, norm):
    """
    经过完整管线: 原始图像 → core管线(pal+idx) → 全局调色板 → rank 坐标
    返回 (3, H, W) 归一化 rank 编码
    """
    pal, idx_map = analyze_image(img_rgb)
    pal_arr = np.array(pal, dtype=np.uint8)
    n = min(len(pal), 256)  # idx_map 是 uint8，最多索引 256 色
    lookup = np.zeros(n, dtype=np.uint16)
    for i in range(n):
        dists = np.sum(np.abs(global_pal.astype(np.int16) - pal_arr[i].astype(np.int16)), axis=1)
        lookup[i] = int(np.argmin(dists))
    gidx = lookup[idx_map.ravel().astype(np.int32)]
    rank_img = np.stack([rank_R[gidx]/norm, rank_G[gidx]/norm, rank_B[gidx]/norm], 0)
    return rank_img.astype(np.float32).reshape(3, H, W)


# ═══════════════════════════════════════════════════════════
#  主流程
# ═══════════════════════════════════════════════════════════

def main():
    files = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith((".png", ".jpg", ".jpeg")))
    if not files:
        print(f"input 目录为空: {INPUT_DIR}")
        return
    print(f"来源: {INPUT_DIR}/ ({len(files)} 帧)")

    # 1. 加载原图和生成线稿
    orig_images, line_images = [], []
    for f in files:
        fp = os.path.join(INPUT_DIR, f)
        img = cv2.imread(fp)
        if img is None:
            continue

        img_small = cv2.resize(img, (W, H))
        img_rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)
        orig_images.append(img_rgb)

        line_gray = get_lineart(img)
        line_rgb = cv2.cvtColor(line_gray, cv2.COLOR_GRAY2RGB)
        line_images.append(line_rgb)
    print(f"  加载完成: {len(orig_images)} 帧")

    # 2. 构建全局调色板
    print("构建全局调色板...")
    global_pal = build_global_palette(orig_images)
    K = len(global_pal)
    print(f"  全局调色板: {K} 色")

    # 先保存全局调色板，再编码 rank（确保推理时可用）
    os.makedirs(SPACE_DATASET_DIR, exist_ok=True)
    np.save(os.path.join(SPACE_DATASET_DIR, "global_palette.npy"), global_pal)
    print(f"  已保存: {SPACE_DATASET_DIR}/global_palette.npy")

    # 3. 三分量 rank 编码表（基于已保存的调色板）
    rank_R, rank_G, rank_B, norm = build_rank_table(global_pal)

    # 4. 编码每帧 → dataset/
    print("编码 rank 数据...")
    for i, (img_rgb, line_rgb) in enumerate(zip(orig_images, line_images)):
        x = pipeline_to_rank(img_rgb, global_pal, rank_R, rank_G, rank_B, norm)
        y = pipeline_to_rank(line_rgb, global_pal, rank_R, rank_G, rank_B, norm)
        np.savez_compressed(
            os.path.join(SPACE_DATASET_DIR, f"refine_{i:04d}.npz"),
            x=x, y=y)
        print(f"  [{i + 1}/{len(orig_images)}] {files[i]}")

    print(f"\n完成! {SPACE_DATASET_DIR}/")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="构建 refine 数据集 → space/dataset/")
    parser.add_argument("--max_frames", type=int, default=0)
    args = parser.parse_args()

    main()
