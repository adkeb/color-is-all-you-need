"""
extend 推理 — 粗色 rank → RankCNN → 细色 rank
================================================
对比: 细色 GT (原始管线) | 粗色 (输入) | RankCNN 预测 | 误差热力图
"""
import cv2, numpy as np, os, sys, time, glob
from sklearn.cluster import MeanShift

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "..", "..", "..", ".."))  # test/end/
sys.path.insert(0, os.path.join(BASE, "..", "..", ".."))        # test/end/branch/

import torch
from space.model import RankCNN
from core.color import analyze_image
from scipy.spatial import cKDTree

EXAM_DIR = os.path.join(BASE, "exam")
DATASET_DIR = os.path.join(BASE, "..", "..", "dataset")
OUT_DIR = os.path.join(BASE, "..", "..", "train_output", "infer_extend")
MODEL_PATH = os.path.join(BASE, "..", "..", "train_output", "rankcnn.pt")
FINE_PAL_PATH = os.path.join(DATASET_DIR, "fine_palette.npy")
COARSE_PAL_PATH = os.path.join(DATASET_DIR, "coarse_palette.npy")
os.makedirs(OUT_DIR, exist_ok=True)

H, W = 180, 320
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_rank_tables(pal):
    K = len(pal)
    oR, oG, oB = [np.argsort(pal[:, i]) for i in range(3)]
    rank_R = np.zeros(K, dtype=np.uint16); rank_G = np.zeros(K, dtype=np.uint16); rank_B = np.zeros(K, dtype=np.uint16)
    for p, i in enumerate(oR): rank_R[i] = p
    for p, i in enumerate(oG): rank_G[i] = p
    for p, i in enumerate(oB): rank_B[i] = p
    return rank_R, rank_G, rank_B, max(K - 1, 1)


def main():
    print(f"设备: {device}")

    # 1. 加载训练时保存的调色板
    if not os.path.exists(FINE_PAL_PATH) or not os.path.exists(COARSE_PAL_PATH):
        print(f"调色板未找到，请先运行 dataset.py")
        return
    fine_pal = np.load(FINE_PAL_PATH)
    coarse_pal = np.load(COARSE_PAL_PATH)
    C, K = len(coarse_pal), len(fine_pal)
    print(f"细色: {K}  粗色: {C} (来自训练数据集)")

    coarse_R, coarse_G, coarse_B, coarse_norm = build_rank_tables(coarse_pal)
    fine_R, fine_G, fine_B, fine_norm = build_rank_tables(fine_pal)

    # 细色→粗色映射
    coarse_arr = coarse_pal.astype(np.int16)
    fine_to_coarse = np.zeros(K, dtype=np.int32)
    for i in range(K):
        dists = np.sum(np.abs(coarse_arr - fine_pal[i].astype(np.int16)), axis=1)
        fine_to_coarse[i] = int(np.argmin(dists))

    fine_norm_val = fine_norm

    # 2. 加载模型
    if not os.path.exists(MODEL_PATH):
        print(f"模型未找到: {MODEL_PATH}")
        return
    model = RankCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    print(f"RankCNN: {model.n_params} 参数")

    # KDTree 查表
    tree = cKDTree(np.stack([fine_R, fine_G, fine_B], axis=1))

    # 3. 扫描 exam
    files = sorted(glob.glob(os.path.join(EXAM_DIR, "*.png")))
    if not files:
        print(f"exam 目录为空: {EXAM_DIR}")
        return
    print(f"测试样本: {len(files)} 帧")

    # 4. 逐帧推理（直接像素→全局调色板，不依赖 idx 图）
    print("=" * 60)
    for fp in files:
        stem = os.path.basename(fp).replace(".png", "")
        img = cv2.imread(fp)
        img_small = cv2.resize(img, (W, H))
        img_rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)

        # 经过完整管线: core(pal+idx) → 细色调色板
        pal, idx_map = analyze_image(img_rgb)
        pal_arr = np.array(pal, dtype=np.uint8)
        n = min(len(pal), 256)
        lookup = np.zeros(n, dtype=np.uint16)
        for j in range(n):
            dists = np.sum(np.abs(fine_pal.astype(np.int16) - pal_arr[j].astype(np.int16)), axis=1)
            lookup[j] = int(np.argmin(dists))
        gidx = lookup[idx_map.ravel().astype(np.int32)]

        # 细色 GT（管线输出 → 细色）
        gt_rgb = fine_pal[gidx].reshape(H, W, 3)
        # 粗色（管线输出 → 细色 → 粗色）
        inp_rgb = coarse_pal[fine_to_coarse[gidx]].reshape(H, W, 3)
        # 模型预测
        x = np.stack([
            coarse_R[fine_to_coarse[gidx]] / coarse_norm,
            coarse_G[fine_to_coarse[gidx]] / coarse_norm,
            coarse_B[fine_to_coarse[gidx]] / coarse_norm,
        ], 0).astype(np.float32).reshape(3, H, W)
        with torch.no_grad():
            pred = model(torch.from_numpy(x[None, ...]).to(device))
        pred_np = pred[0].cpu().numpy().transpose(1, 2, 0)
        _, out_idx = tree.query((pred_np * fine_norm_val).clip(0, K - 1).reshape(-1, 3))
        out_rgb = fine_pal[out_idx].astype(np.uint8).reshape(H, W, 3)

        # 四面板
        grid = np.zeros((H, W * 4, 3), dtype=np.uint8)
        grid[:, :W] = cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2BGR)
        grid[:, W:2 * W] = cv2.cvtColor(inp_rgb, cv2.COLOR_RGB2BGR)
        grid[:, 2 * W:3 * W] = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

        diff = np.abs(out_rgb.astype(np.int16) - gt_rgb.astype(np.int16)).max(axis=2)
        diff_viz = np.clip(diff * 4, 0, 255).astype(np.uint8)
        grid[:, 3 * W:] = cv2.applyColorMap(diff_viz, cv2.COLORMAP_JET)

        for txt, pos in [("Fine GT", (5, 15)), ("Coarse(in)", (W + 5, 15)),
                         ("RankCNN", (2 * W + 5, 15)), ("Error", (3 * W + 5, 15))]:
            cv2.putText(grid, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)

        cv2.imwrite(os.path.join(OUT_DIR, f"{stem}_infer.png"), grid)

        def psnr(a, b):
            mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
            return 20 * np.log10(255 / max(np.sqrt(mse), 1e-10))

        p_in = psnr(gt_rgb, inp_rgb)
        p_out = psnr(gt_rgb, out_rgb)
        print(f"  {stem:20s}  PSNR: 粗色={p_in:.1f}dB → 预测={p_out:.1f}dB")

    print("=" * 60)
    print(f"完成! 输出: {OUT_DIR}/")


if __name__ == "__main__":
    main()
