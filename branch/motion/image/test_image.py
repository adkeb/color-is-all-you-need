"""
image 级测试 — 流式决策 + 重建评估 + 可视化
============================================
测试流程:
  1. 从 data/ 加载预处理数据
  2. 执行 4 规则流式决策 (policy.process_streaming)
  3. 重建帧序列 (rebuild.rebuild_sequence)
  4. 输出评估指标 + 对比图/视频
"""
import cv2, sys, os, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))     # test/end/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))          # test/end/branch/

from motion.config import W, H
from motion.preprocess import load_range
from motion.image.policy import process_streaming
from motion.image.rebuild import rebuild_sequence, psnr


# ═══════════════════════════════════════════════════════════
#  可视化工具
# ═══════════════════════════════════════════════════════════

def save_compare_frames(orig_list, recon_list, start, out_dir):
    """
    三面板对比图: 原始 | 重建 | 差值热力图
    orig_list: [(fn, rgb), ...]  原始帧
    recon_list: [(fn, rgb), ...] 重建帧
    """
    os.makedirs(out_dir, exist_ok=True)
    h, w = orig_list[0][1].shape[:2]
    for (fn_o, orig), (fn_r, recon) in zip(orig_list, recon_list):
        diff = np.abs(orig.astype(np.int16) - recon.astype(np.int16)).max(axis=2)
        heat = np.clip(diff * 4, 0, 255).astype(np.uint8)
        heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_JET),
                                cv2.COLOR_BGR2RGB)

        grid = np.zeros((h, w * 3, 3), dtype=np.uint8)
        grid[:, :w] = orig
        grid[:, w:2 * w] = recon
        grid[:, 2 * w:] = heat_rgb

        cv2.putText(grid, f"Orig {fn_o}", (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(grid, f"Recon {fn_r}", (w + 5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(grid, "Diff x4", (2 * w + 5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        cv2.imwrite(os.path.join(out_dir, f"compare_{fn_o:04d}.png"),
                    cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def synthesize_videos(orig_list, recon_list, start, out_dir, fps=24):
    """合成对比视频（三面板 + 原版 + 重建版）"""
    h, w = orig_list[0][1].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    out_cmp = cv2.VideoWriter(os.path.join(out_dir, "compare.mp4"),
                              fourcc, fps, (w * 3, h))
    out_orig = cv2.VideoWriter(os.path.join(out_dir, "original.mp4"),
                               fourcc, fps, (w, h))
    out_recon = cv2.VideoWriter(os.path.join(out_dir, "recon.mp4"),
                                fourcc, fps, (w, h))

    for i in range(len(orig_list)):
        fn = start + i
        img_cmp = cv2.imread(os.path.join(out_dir, f"compare_{fn:04d}.png"))
        if img_cmp is not None:
            out_cmp.write(img_cmp)
        out_orig.write(cv2.cvtColor(orig_list[i][1], cv2.COLOR_RGB2BGR))
        out_recon.write(cv2.cvtColor(recon_list[i][1], cv2.COLOR_RGB2BGR))

    out_cmp.release()
    out_orig.release()
    out_recon.release()
    print(f"  视频已保存: compare.mp4, original.mp4, recon.mp4")


# ═══════════════════════════════════════════════════════════
#  原始帧提取
# ═══════════════════════════════════════════════════════════

def extract_orig_rgbs(data, start):
    """从预处理数据还原原始 RGB 帧（作为 ground truth）"""
    frames = []
    for fn, d in zip(range(start, start + len(data)), data):
        pa = d["pal"]
        idx = d["idx"]
        rgb = np.array([pa[i] for i in idx.ravel()], dtype=np.uint8).reshape(H, W, 3)
        frames.append((fn, rgb))
    return frames


# ═══════════════════════════════════════════════════════════
#  主测试
# ═══════════════════════════════════════════════════════════

def test_image(start=1, end=60, bandwidth=None, rare_pct=None, save_visuals=True):
    """运行完整的 image 级测试"""
    from motion.config import IMAGE_MS_BANDWIDTH, IMAGE_MS_RARE_PCT
    if bandwidth is None:
        bandwidth = IMAGE_MS_BANDWIDTH
    if rare_pct is None:
        rare_pct = IMAGE_MS_RARE_PCT

    n_frames = end - start + 1
    print(f"{'='*60}")
    print(f"  image 测试: 帧 {start}~{end}  ({n_frames} 帧)")
    print(f"  MeanShift: bandwidth={bandwidth}, rare_pct={rare_pct}%")
    print(f"{'='*60}")

    # ── 1. 加载 ──
    print("\n[1/4] 加载预处理数据...")
    t0 = time.time()
    data = load_range(start, end)
    if not data:
        print("  ⚠ 没有预处理数据，请先运行 preprocess.py")
        return
    print(f"  加载 {len(data)} 帧, {time.time() - t0:.2f}s")

    # ── 2. 流式决策 ──
    print("\n[2/4] 流式决策 (4 规则)...")
    t0 = time.time()
    queue = process_streaming(data, start, end, bandwidth, rare_pct)
    dt = time.time() - t0

    n_kf = sum(1 for e in queue if e["type"] == "kf")
    n_delta = sum(1 for e in queue if e["type"] == "delta")
    n_skip = sum(1 for e in queue if e["type"] == "skip")
    total_cost = sum(
        e.get("kf_cost" if e["type"] == "kf" else "delta_cost", 0)
        for e in queue if e["type"] != "skip"
    )

    print(f"  决策耗时: {dt:.2f}s")
    print(f"\n  {'帧':>4} {'类型':>6} {'原因':>10} | {'KF开销':>7} {'Delta开销':>8} {'变化px':>8} {'Gap':>4}")
    print(f"  {'-' * 55}")
    for e in queue:
        print(f"  {e['n']:>4} {e['type']:>6} {e.get('reason', ''):>10} | "
              f"{e.get('kf_cost', 0):>7} {e.get('delta_cost', 0):>8} "
              f"{e.get('changed_pixels', 0):>8} {e.get('gap', '-'):>4}")
    print(f"  {'-' * 55}")
    print(f"  总计 {n_frames} 帧 | KF={n_kf}  Delta={n_delta}  Skip={n_skip}")
    print(f"  传输体积: {total_cost}B ({total_cost / 1024:.1f}KB)  "
          f"平均 {total_cost / n_frames:.0f}B/帧")

    # ── 3. 重建 ──
    print("\n[3/4] BFS 重建...")
    t0 = time.time()
    recon_frames, metrics = rebuild_sequence(queue, start, end)
    dt = time.time() - t0
    print(f"  重建耗时: {dt:.2f}s")
    print(f"  重建 {len(recon_frames)} 帧")

    # ── 4. PSNR ──
    print("\n[4/4] PSNR 评估 + 可视化...")
    orig_rgbs = extract_orig_rgbs(data, start)
    psnr_list = []
    for (fn_o, orig), (fn_r, recon) in zip(orig_rgbs, recon_frames):
        v = psnr(orig, recon)
        psnr_list.append((fn_o, v))
    avg_psnr = sum(v for _, v in psnr_list) / max(len(psnr_list), 1)

    print(f"  平均 PSNR: {avg_psnr:.2f} dB")

    # ── 5. 可视化 ──
    if save_visuals:
        out_dir = os.path.join(os.path.dirname(__file__), "output")
        print(f"\n保存可视化到 {out_dir}/...")
        save_compare_frames(orig_rgbs, recon_frames, start, out_dir)
        synthesize_videos(orig_rgbs, recon_frames, start, out_dir)

    # ── 汇总 ──
    print(f"\n{'=' * 60}")
    print(f"  汇总")
    print(f"{'=' * 60}")
    print(f"  帧范围:       {start}~{end} ({n_frames} 帧)")
    print(f"  KF/Delta/Skip: {n_kf}/{n_delta}/{n_skip}")
    print(f"  传输体积:     {total_cost}B ({total_cost / 1024:.1f}KB)")
    print(f"  平均 PSNR:    {avg_psnr:.2f} dB")
    if n_frames > 1:
        bps = total_cost * 24 / n_frames
        print(f"  等效码率:     {bps:.0f} B/s ({bps * 8 / 1000:.0f} kbps)")
    print(f"{'=' * 60}")

    return {
        "queue": queue,
        "recon_frames": recon_frames,
        "metrics": metrics,
        "psnr_list": psnr_list,
        "avg_psnr": avg_psnr,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="image 级流式决策测试")
    parser.add_argument("--start", type=int, default=1, help="起始帧号")
    parser.add_argument("--end", type=int, default=192, help="结束帧号")
    parser.add_argument("--bandwidth", type=int, default=None, help="MeanShift 带宽")
    parser.add_argument("--rare_pct", type=int, default=None, help="保护色百分比")
    parser.add_argument("--no_visuals", action="store_true", help="不保存可视化")
    args = parser.parse_args()

    result = test_image(args.start, args.end, args.bandwidth,
                        args.rare_pct, save_visuals=not args.no_visuals)
