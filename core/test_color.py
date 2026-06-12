"""
颜色管线测试（Core 重构版）
============================
测试 analyze_image 的新接口 (palette, idx_map)，
同时调用内部函数展示区域级信息。

测试内容:
  1. analyze_image 统一接口 → palette + idx_map
  2. segment_foreground/segment_background → 区域细节
  3. 预去重前后颜色数对比
  4. 重建质量评估 (PSNR)
  5. 可视化输出: 分区图 + 重建对比图
"""
import cv2, numpy as np, os, sys, time

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(BASE))  # 加入 test17/ 以便找到 config

from color import analyze_image, segment_foreground, segment_background
from region import detect_saliency
from config import TARGET

# 帧图片在 core/input/
FRAMES_DIR = os.path.join(BASE, "input")
OUT_DIR = os.path.join(BASE, "test_output")
os.makedirs(OUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════
#  工具
# ═══════════════════════════════════════════════════════════

def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32))**2)
    return 20 * np.log10(255 / max(np.sqrt(mse), 1e-10))


# ═══════════════════════════════════════════════════════════
#  测试主函数
# ═══════════════════════════════════════════════════════════

def test_color(frame_num=1, full=False):
    # ── 加载帧 ──
    path = os.path.join(FRAMES_DIR, f"frame{frame_num:04d}.png")
    if not os.path.exists(path):
        print(f"帧不存在: {path}")
        return
    img_bgr = cv2.imread(path)
    s = cv2.resize(img_bgr, TARGET)
    img_rgb = cv2.cvtColor(s, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    print(f"{'='*60}")
    print(f"  帧 {frame_num}  |  分辨率 {w}×{h}")
    print(f"{'='*60}")

    # ── 显著性检测 ──
    mask_b = detect_saliency(img_bgr)
    mask_small = cv2.resize(mask_b.astype(np.uint8), TARGET,
                            interpolation=cv2.INTER_NEAREST) > 0
    fg_ratio = mask_small.sum() / mask_small.size * 100
    print(f"\n【显著性】前景 {fg_ratio:.1f}% ({mask_small.sum()}px)"
          f"  |  背景 {100-fg_ratio:.1f}% ({mask_small.size - mask_small.sum()}px)")

    # ═══════════════════════════════════════════════════════════
    #  1. 调用内部函数 → 区域级信息
    # ═══════════════════════════════════════════════════════════

    print(f"\n【区域划分】")

    t0 = time.time()
    if not mask_small.any():
        print("  ⚠ 无前景区域, 整图视为背景")
        n_fg = 0
        n_bg_all = 0
        fg_global = []
        fg_palettes = {}
        bg_palettes = {}
        n_bg, bg_pal = 0, {}
    else:
        fg_l, n_fg, fp, gp = segment_foreground(img_rgb, mask_small)
        bg_l, n_bg, bp = segment_background(img_rgb, mask_small)

        fg_global = list(gp)
        fg_palettes = fp
        bg_palettes = bp

        # 前景统计
        print(f"  前景: {n_fg} 区  |  全局色: {len(fg_global)} 种")
        total_fg_local = 0
        for rid in range(n_fg):
            lc = fp.get(rid, {}).get("local_colors", [])
            total_fg_local += len(lc)
            px_count = (fg_l == rid).sum()
            print(f"    区{rid}: {px_count:>6}px  |  局部色 {len(lc)} 种"
                  + (f"  {lc}" if full and len(lc) <= 4 else ""))

        # 背景统计
        print(f"  背景: {n_bg} 区")
        total_bg = 0
        for rid in range(n_bg):
            cols = bp.get(rid, [])
            total_bg += len(cols)
            px_count = (bg_l == rid).sum()
            print(f"    区{rid}: {px_count:>6}px  |  {len(cols)} 色"
                  + (f"  {cols}" if full and len(cols) <= 4 else ""))

        color_before_dedup = len(fg_global) + total_fg_local + total_bg
        print(f"  去重前总色数: {color_before_dedup}")
        dt_reg = time.time() - t0

    # ═══════════════════════════════════════════════════════════
    #  2. analyze_image 统一接口
    # ═══════════════════════════════════════════════════════════

    print(f"\n【统一接口 analyze_image】")

    t0 = time.time()
    palette, idx_map = analyze_image(img_rgb, mask_small)
    dt = time.time() - t0

    n_colors = len(palette)
    print(f"  去重后调色板: {n_colors} 色  (耗时 {dt*1000:.0f}ms)")

    if full:
        print(f"  调色板明细:")
        for i, c in enumerate(palette):
            print(f"    [{i:3d}] RGB{c}")

    # ── 重建图像 ──
    fine = np.array(palette, dtype=np.uint8)[idx_map]
    psnr_val = psnr(fine, img_rgb)
    max_idx = int(idx_map.max())
    print(f"  重建 PSNR: {psnr_val:.2f} dB")
    print(f"  索引图范围: 0~{max_idx}  (uint8, 使用率 {max_idx+1}/{n_colors})")

    # ═══════════════════════════════════════════════════════════
    #  3. 可视化输出
    # ═══════════════════════════════════════════════════════════

    print(f"\n【可视化】输出目录: {OUT_DIR}/")
    stem = f"frame{frame_num:04d}"

    # ── 分区示意图 (调用内部函数的结果) ──
    if n_fg > 0:
        region_map = _draw_region_map(img_rgb, fg_l, bg_l, n_fg, n_bg)
        region_path = os.path.join(OUT_DIR, f"{stem}_regions.png")
        cv2.imwrite(region_path, cv2.cvtColor(region_map, cv2.COLOR_RGB2BGR))
        print(f"  [region]  区域划分图        → {stem}_regions.png")
    else:
        print(f"  [region]  无前景, 跳过区域图")

    # ── 原图 ──
    cv2.imwrite(os.path.join(OUT_DIR, f"{stem}_original.png"),
                cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))

    # ── 重建图 vs 原图 ──
    diff = np.abs(fine.astype(np.int16) - img_rgb.astype(np.int16)).max(axis=2)
    diff_viz = np.clip(diff * 4, 0, 255).astype(np.uint8)

    cv2.imwrite(os.path.join(OUT_DIR, f"{stem}_fine.png"),
                cv2.cvtColor(fine, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(OUT_DIR, f"{stem}_diff.png"), diff_viz)

    # ── 并列对比图 ──
    h_img, w_img = img_rgb.shape[:2]
    grid = np.zeros((h_img, w_img * 2, 3), dtype=np.uint8)
    grid[:, :w_img] = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    grid[:, w_img:] = cv2.cvtColor(fine, cv2.COLOR_RGB2BGR)
    cv2.putText(grid, f"Original  frame{frame_num}", (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.putText(grid, f"Fine  {n_colors}colors  PSNR={psnr_val:.1f}dB",
                (w_img + 5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.imwrite(os.path.join(OUT_DIR, f"{stem}_compare.png"), grid)
    print(f"  [compare] 原图 vs 重建对比   → {stem}_compare.png")
    print(f"  [diff]    误差热力图         → {stem}_diff.png")

    # ── 掩码可视化 ──
    mask_img = (mask_small.astype(np.uint8) * 255)
    overlay = img_rgb.copy()
    overlay[mask_small] = (overlay[mask_small] * 0.6
                           + np.array([255, 0, 0]) * 0.4).astype(np.uint8)
    overlay[~mask_small] = (overlay[~mask_small] * 0.3).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT_DIR, f"{stem}_mask.png"), mask_img)
    cv2.imwrite(os.path.join(OUT_DIR, f"{stem}_overlay.png"),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"  [mask]    显著性掩码         → {stem}_mask.png")
    print(f"  [overlay] 前景叠加(红)       → {stem}_overlay.png")

    # ── 调色板色卡 ──
    swatch = _draw_palette_swatch(palette)
    cv2.imwrite(os.path.join(OUT_DIR, f"{stem}_palette.png"), swatch)
    print(f"  [palette] 调色板色卡         → {stem}_palette.png  ({n_colors}色)")

    print(f"\n{'='*60}")
    print(f"  完成! 共输出 8 张可视化图片")
    print(f"{'='*60}")


# ═══════════════════════════════════════════════════════════
#  可视化辅助
# ═══════════════════════════════════════════════════════════

def _draw_region_map(img_rgb, fg_labels, bg_labels, n_fg, n_bg):
    """每个区域随机色 + 边缘白色描边"""
    h, w = img_rgb.shape[:2]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    np.random.seed(42)
    for rid in range(n_fg):
        mask = (fg_labels == rid)
        canvas[mask] = np.random.randint(60, 200, 3, dtype=np.uint8)
    for rid in range(n_bg):
        mask = (bg_labels == rid)
        canvas[mask] = np.random.randint(60, 200, 3, dtype=np.uint8)
    gray = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 10, 50)
    canvas[edges > 0] = [255, 255, 255]
    return canvas


def _draw_palette_swatch(palette, swatch_w=320, bar_h=24):
    """绘制调色板色条: 每色一个色块水平排列"""
    n = len(palette)
    if n == 0:
        return np.zeros((bar_h, swatch_w, 3), dtype=np.uint8)
    # 每色宽度, 至少 8px
    cw = max(8, swatch_w // n)
    total_w = cw * n
    swatch = np.zeros((bar_h, total_w, 3), dtype=np.uint8)
    for i, c in enumerate(palette):
        swatch[:, i*cw:(i+1)*cw] = c
    # 缩放到 swatch_w
    if total_w != swatch_w:
        swatch = cv2.resize(swatch, (swatch_w, bar_h), interpolation=cv2.INTER_NEAREST)
    return swatch


# ═══════════════════════════════════════════════════════════
#  多帧测试
# ═══════════════════════════════════════════════════════════

def test_multi(count=5):
    """连续测试多帧, 统计 PSNR 和颜色数变化"""
    print(f"\n{'='*60}")
    print(f"  多帧测试 (前 {count} 帧)")
    print(f"{'='*60}")
    print(f"{'帧号':>6} | {'FG%':>5} | {'FG区':>4} | {'BG区':>4} | {'色数':>4} | {'PSNR':>6}")
    print("-" * 42)

    psnr_list, color_list = [], []
    for n in range(1, count + 1):
        path = os.path.join(FRAMES_DIR, f"frame{n:04d}.png")
        if not os.path.exists(path):
            break

        img_bgr = cv2.imread(path)
        s = cv2.resize(img_bgr, TARGET)
        img_rgb = cv2.cvtColor(s, cv2.COLOR_RGB2BGR)
        mask_b = detect_saliency(img_bgr)
        mask_small = cv2.resize(mask_b.astype(np.uint8), TARGET,
                                interpolation=cv2.INTER_NEAREST) > 0

        palette, idx_map = analyze_image(img_rgb, mask_small)
        fine = np.array(palette, dtype=np.uint8)[idx_map]
        p = psnr(fine, img_rgb)

        fg_pct = mask_small.sum() / mask_small.size * 100
        n_fg = 0
        if mask_small.any():
            _, n_fg, _, _ = segment_foreground(img_rgb, mask_small)
        _, n_bg, _ = segment_background(img_rgb, mask_small)

        psnr_list.append(p)
        color_list.append(len(palette))
        print(f"  {n:4d} | {fg_pct:4.1f}% | {n_fg:3d}  | {n_bg:3d}  | {len(palette):3d} | {p:5.1f}")

    if psnr_list:
        print("-" * 42)
        print(f"  {'平均':>4} |       |      |      | {np.mean(color_list):3.0f} | {np.mean(psnr_list):5.1f}")


# ═══════════════════════════════════════════════════════════
#  入口
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Core 颜色管线测试")
    parser.add_argument("--frame", type=int, default=1, help="测试帧号")
    parser.add_argument("--full", action="store_true", help="显示完整调色板明细")
    parser.add_argument("--multi", type=int, default=0, help="多帧测试数量")
    args = parser.parse_args()

    if args.multi > 0:
        test_multi(args.multi)
    else:
        test_color(args.frame, args.full)
