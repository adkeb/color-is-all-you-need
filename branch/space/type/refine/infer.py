"""
refine 推理 — 原图 → RankCNN 预测线稿
=========================================
对比: 原图 | Anime2Sketch (GT) | RankCNN (预测) | 误差热力图

使用前: 确保 space/dataset/global_palette.npy 存在（由 dataset.py 生成）
"""
import cv2, numpy as np, os, sys, time, importlib.util

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "..", "..", "..", ".."))  # test/end/
sys.path.insert(0, os.path.join(BASE, "..", "..", ".."))        # test/end/branch/

import torch
from space.model import RankCNN
from core.color import analyze_image
from scipy.spatial import cKDTree

EXAM_DIR = os.path.join(BASE, "exam")
DATASET_DIR = os.path.join(BASE, "..", "..", "dataset")
OUT_DIR = os.path.join(BASE, "..", "..", "train_output", "infer_refine")
MODEL_PATH = os.path.join(BASE, "..", "..", "train_output", "rankcnn.pt")
PAL_PATH = os.path.join(DATASET_DIR, "global_palette.npy")
os.makedirs(OUT_DIR, exist_ok=True)

H, W = 180, 320
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════
#  Anime2Sketch
# ═══════════════════════════════════════════════════════════

A2S_DIR = os.path.join(BASE, "model", "Anime2Sketch")
_a2s_data = _a2s_model = _a2s_device = None


def _load_a2s():
    global _a2s_data, _a2s_model, _a2s_device
    if _a2s_model is not None:
        return
    spec_d = importlib.util.spec_from_file_location("a2s_d", os.path.join(A2S_DIR, "data.py"))
    spec_m = importlib.util.spec_from_file_location("a2s_m", os.path.join(A2S_DIR, "model.py"))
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
    return cv2.resize(line_gray, (W, H), interpolation=cv2.INTER_AREA)


# ═══════════════════════════════════════════════════════════
#  编码/解码工具（与 dataset.py 共享同一套逻辑）
# ═══════════════════════════════════════════════════════════

def build_rank_table(pal):
    """调色板 → 三分量 rank 编码表"""
    K = len(pal)
    oR, oG, oB = [np.argsort(pal[:, i]) for i in range(3)]
    rank_R = np.zeros(K, dtype=np.uint16); rank_G = np.zeros(K, dtype=np.uint16); rank_B = np.zeros(K, dtype=np.uint16)
    for p, i in enumerate(oR): rank_R[i] = p
    for p, i in enumerate(oG): rank_G[i] = p
    for p, i in enumerate(oB): rank_B[i] = p
    return rank_R, rank_G, rank_B, max(K - 1, 1)


def pipeline_to_rank(img_rgb, global_pal, rank_R, rank_G, rank_B, norm):
    """经过完整管线: core(pal+idx) → 全局调色板 → rank"""
    pal, idx_map = analyze_image(img_rgb)
    pal_arr = np.array(pal, dtype=np.uint8)
    n = min(len(pal), 256)
    lookup = np.zeros(n, dtype=np.uint16)
    for i in range(n):
        dists = np.sum(np.abs(global_pal.astype(np.int16) - pal_arr[i].astype(np.int16)), axis=1)
        lookup[i] = int(np.argmin(dists))
    gidx = lookup[idx_map.ravel().astype(np.int32)]
    rank_img = np.stack([rank_R[gidx]/norm, rank_G[gidx]/norm, rank_B[gidx]/norm], 0)
    return rank_img.astype(np.float32).reshape(1, 3, H, W)


# ═══════════════════════════════════════════════════════════
#  推理
# ═══════════════════════════════════════════════════════════

def infer(img_path, model, global_pal, rank_R, rank_G, rank_B, norm):
    """推理单张图片 → (pred_rgb, img_rgb, a2s_rgb)"""
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None

    img_small = cv2.resize(img_bgr, (W, H))
    img_rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)

    # GT 线稿
    a2s_gray = get_lineart(img_bgr)
    a2s_rgb = cv2.cvtColor(a2s_gray, cv2.COLOR_GRAY2RGB)

    # 编码 → 模型 → 解码
    x = pipeline_to_rank(img_rgb, global_pal, rank_R, rank_G, rank_B, norm)
    with torch.no_grad():
        pred = model(torch.from_numpy(x).to(device))
    pred_np = pred[0].cpu().numpy().transpose(1, 2, 0)

    tree = cKDTree(np.stack([rank_R, rank_G, rank_B], axis=1))
    _, nearest = tree.query((pred_np * norm).clip(0, len(global_pal) - 1).reshape(-1, 3))
    pred_rgb = global_pal[nearest].astype(np.uint8).reshape(H, W, 3)

    return pred_rgb, img_rgb, a2s_rgb


def main():
    print(f"设备: {device}")

    # 1. 加载训练时保存的全局调色板（必须与训练时一致）
    if not os.path.exists(PAL_PATH):
        print(f"全局调色板未找到: {PAL_PATH}")
        print("请先运行 dataset.py 生成数据")
        return
    global_pal = np.load(PAL_PATH)
    rank_R, rank_G, rank_B, norm = build_rank_table(global_pal)
    print(f"全局调色板: {len(global_pal)} 色 (来自训练数据集)")

    # 2. 加载模型
    if not os.path.exists(MODEL_PATH):
        print(f"模型未找到: {MODEL_PATH}")
        return
    model = RankCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    print(f"RankCNN: {model.n_params} 参数")

    # 3. 扫描 exam 图片
    files = sorted(f for f in os.listdir(EXAM_DIR) if f.endswith((".png", ".jpg", ".jpeg")))
    if not files:
        print(f"exam 目录为空: {EXAM_DIR}")
        return
    print(f"测试样本: {len(files)} 张")

    # 4. 逐张推理
    print("=" * 60)
    for f in files:
        path = os.path.join(EXAM_DIR, f)
        result = infer(path, model, global_pal, rank_R, rank_G, rank_B, norm)
        if result is None:
            continue
        pred_rgb, img_rgb, a2s_rgb = result
        stem = f.replace(".png", "").replace(".jpg", "")

        grid = np.zeros((H * 2, W * 2, 3), dtype=np.uint8)
        grid[:H, :W] = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        grid[:H, W:] = cv2.cvtColor(a2s_rgb, cv2.COLOR_RGB2BGR)
        grid[H:, :W] = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR)

        diff = np.abs(pred_rgb.astype(np.int16) - a2s_rgb.astype(np.int16)).max(axis=2)
        diff_viz = np.clip(diff * 4, 0, 255).astype(np.uint8)
        grid[H:, W:] = cv2.applyColorMap(diff_viz, cv2.COLORMAP_JET)

        for txt, pos in [("Original", (5, 15)), ("Anime2Sketch", (W + 5, 15)),
                         ("RankCNN", (5, H + 15)), ("Error", (W + 5, H + 15))]:
            cv2.putText(grid, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)

        cv2.imwrite(os.path.join(OUT_DIR, f"{stem}_infer.png"), grid)
        cv2.imwrite(os.path.join(OUT_DIR, f"{stem}_pred.png"),
                    cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR))

        mae = np.abs(pred_rgb.astype(np.int16) - a2s_rgb.astype(np.int16)).mean()
        print(f"  {f:20s}  MAE={mae:.1f}")

    print("=" * 60)
    print(f"完成! 输出: {OUT_DIR}/")


if __name__ == "__main__":
    main()
