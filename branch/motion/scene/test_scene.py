"""
scene 级测试 — 镜头级时序平滑 + 重建评估
=========================================
测试流程:
  1. 从 data/ 加载预处理数据
  2. 构建全局调色板 + 三分量 rank 中值平滑 (smooth.smooth_sequence)
  3. BFS 细色重建 (rebuild.reconstruct_fine)
  4. Delta 压缩对比分析 (rebuild.analyze_deltas)
  5. （可选）保存对比图/视频
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))     # test/end/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))          # test/end/branch/

from motion.scene import smooth
from motion.scene import rebuild
from motion.image.rebuild import psnr

# scene 测试默认帧范围（对应 draw 原数据）
_TEST_START = 133
_TEST_END = 192


def test_scene(start=_TEST_START, end=_TEST_END,
               fine_bw=None, coarse_bw=None, osc_thresh=None,
               save_visuals=True):
    """运行完整的 scene 级测试"""
    from motion.config import SCENE_FINE_BW, SCENE_COARSE_BW, SCENE_OSC_THRESH
    if fine_bw is None:
        fine_bw = SCENE_FINE_BW
    if coarse_bw is None:
        coarse_bw = SCENE_COARSE_BW
    if osc_thresh is None:
        osc_thresh = SCENE_OSC_THRESH

    n_frames = end - start + 1
    print(f"{'=' * 60}")
    print(f"  scene 测试: 帧 {start}~{end} ({n_frames} 帧)")
    print(f"  MeanShift: fine_bw={fine_bw}, coarse_bw={coarse_bw}")
    print(f"  振荡阈值:  osc_thresh={osc_thresh}")
    print(f"{'=' * 60}")

    # ── 1. 平滑 ──
    print("\n[1/4] 三分量 rank 中值平滑...")
    t0 = time.time()
    result = smooth.smooth_sequence(start, end, fine_bw, coarse_bw, osc_thresh)
    dt = time.time() - t0
    print(f"  平滑耗时: {dt:.2f}s")
    print(f"  细色调色板: {len(result['fine_pal'])} 色")
    print(f"  粗色调色板: {len(result['coarse_pal'])} 色")
    print(f"  振荡像素: {result['osc_mask'].mean() * 100:.1f}%")

    # ── 2. BFS 重建 ──
    print("\n[2/4] BFS 细色重建...")
    t0 = time.time()
    smooth_fine_rgbs, orig_fine_rgbs, orig_coarse_rgbs = \
        rebuild.reconstruct_fine(result)
    dt = time.time() - t0
    print(f"  BFS 耗时: {dt:.2f}s")
    print(f"  重建 {len(smooth_fine_rgbs)} 帧")

    # ── 3. Delta 分析 ──
    print("\n[3/4] Delta 压缩对比...")
    t0 = time.time()
    delta_report = rebuild.analyze_deltas(
        result["orig_coarse"], result["smoothed_coarse"])
    dt = time.time() - t0
    print(f"  Delta 分析耗时: {dt:.2f}s")

    # ── 4. PSNR 评估 ──
    print("\n[4/4] PSNR 评估...")
    recon_pairs = [(start + i, smooth_fine_rgbs[i]) for i in range(len(smooth_fine_rgbs))]
    orig_pairs = [(start + i, orig_fine_rgbs[i]) for i in range(len(orig_fine_rgbs))]

    psnr_list = []
    for (fn_o, orig), (fn_r, recon) in zip(orig_pairs, recon_pairs):
        v = psnr(orig, recon)
        psnr_list.append((fn_o, v))
    avg_psnr = sum(v for _, v in psnr_list) / max(len(psnr_list), 1)
    print(f"  平均 PSNR: {avg_psnr:.2f} dB")

    # ── 5. 可视化 ──
    if save_visuals:
        out_dir = os.path.join(os.path.dirname(__file__), "output")
        print(f"\n[5/5] 保存可视化到 {out_dir}/...")
        rebuild.save_compare_frames(orig_fine_rgbs, smooth_fine_rgbs, start, out_dir)
        rebuild.synthesize_videos(orig_fine_rgbs, smooth_fine_rgbs, start, out_dir)

    # ── 汇总 ──
    print(f"\n{'=' * 60}")
    print(f"  汇总")
    print(f"{'=' * 60}")
    print(f"  帧范围:       {start}~{end} ({n_frames} 帧)")
    print(f"  细色/粗色:    {len(result['fine_pal'])} / {len(result['coarse_pal'])}")
    print(f"  振荡像素:     {result['osc_mask'].mean() * 100:.1f}%")
    print(f"  原始总 zlib:  {sum(delta_report['orig_zlib'])}B")
    print(f"  平滑后总 zlib: {sum(delta_report['smooth_zlib'])}B")
    print(f"  节省:         {delta_report['savings_pct']:.1f}%")
    print(f"  KF 触发: 原={delta_report['orig_kf_count']}/{n_frames - 1}  "
          f"平滑={delta_report['smooth_kf_count']}/{n_frames - 1}")
    print(f"  平均 PSNR:    {avg_psnr:.2f} dB")
    print(f"{'=' * 60}")

    return {
        "smooth_result": result,
        "smooth_fine_rgbs": smooth_fine_rgbs,
        "orig_fine_rgbs": orig_fine_rgbs,
        "delta_report": delta_report,
        "psnr_list": psnr_list,
        "avg_psnr": avg_psnr,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="scene 级时序优化测试")
    parser.add_argument("--start", type=int, default=_TEST_START)
    parser.add_argument("--end", type=int, default=_TEST_END)
    parser.add_argument("--fine_bw", type=int, default=None, help="细色 MeanShift 带宽")
    parser.add_argument("--coarse_bw", type=int, default=None, help="粗色 MeanShift 带宽")
    parser.add_argument("--osc_thresh", type=float, default=None, help="振荡比阈值")
    parser.add_argument("--no_visuals", action="store_true", help="不保存可视化")
    args = parser.parse_args()

    result = test_scene(args.start, args.end,
                        args.fine_bw, args.coarse_bw, args.osc_thresh,
                        save_visuals=not args.no_visuals)
