"""
预处理：原始帧 → core 管线 → data/ 缓存
==========================================
职责单一：将 frames/ 中的源帧通过 core 颜色管线，
          保存为 data/{frame}.npz (pal, idx, n)。

image 和 scene 各自加载 data/ 中的数据，
并根据自己的范围构建粗簇/细色。
"""
import cv2, numpy as np, os, sys, time

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "..", ".."))        # test/end/
sys.path.insert(0, os.path.join(BASE, ".."))              # test/end/branch/

from config import TARGET
from core.color import analyze_image
from motion.config import FRAMES_DIR, DATA_DIR, W, H


def pad_palette(pal, max_n=256):
    """补齐调色板到固定长度（便于统一存储）"""
    arr = np.zeros((max_n, 3), dtype=np.uint8)
    n = min(len(pal), max_n)
    arr[:n] = np.array(pal[:n], dtype=np.uint8)
    return arr


def preprocess_range(start, end):
    """
    对帧范围 [start, end] 执行 core 管线，保存到 data/。

    每帧保存：
        pal: (256,3) uint8   调色板（补齐到 256）
        idx: (H,W) uint8     索引图
        n:   int             实际颜色数
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    n_frames = end - start + 1
    print(f"预处理 {n_frames} 帧 ({start}~{end})...")

    for i, fn in enumerate(range(start, end + 1)):
        fp = os.path.join(FRAMES_DIR, f"frame{fn:04d}.png")
        img = cv2.imread(fp)
        if img is None:
            print(f"  [{i+1}/{n_frames}] 帧 {fn} 不存在，跳过")
            continue

        img_small = cv2.resize(img, (W, H))
        img_rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)

        t0 = time.time()
        pal, idx_map = analyze_image(img_rgb)
        dt = time.time() - t0

        np.savez_compressed(
            os.path.join(DATA_DIR, f"frame{fn:04d}.npz"),
            pal=pad_palette(pal),
            idx=idx_map.astype(np.uint8),
            n=len(pal),
        )
        print(f"  [{i+1}/{n_frames}] frame{fn:04d}: {len(pal)}色, {dt:.2f}s")

    print(f"\n完成! 已保存到 {DATA_DIR}/")


def load_frame_data(fn):
    """加载单帧预处理数据"""
    fp = os.path.join(DATA_DIR, f"frame{fn:04d}.npz")
    if not os.path.exists(fp):
        return None
    d = np.load(fp)
    return {
        "pal": d["pal"][:int(d["n"])],
        "idx": d["idx"],
        "n": int(d["n"]),
    }


def load_range(start, end):
    """加载帧范围 [start, end] 的所有预处理数据"""
    frames = []
    for fn in range(start, end + 1):
        data = load_frame_data(fn)
        if data is None:
            print(f"  ⚠ 帧 {fn} 未预处理，跳过")
            continue
        frames.append(data)
    return frames


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=192)
    args = parser.parse_args()
    preprocess_range(args.start, args.end)
