"""
场景重建 — scene 级细色重建 + 对比评估
========================================
职责：将 smooth.py 的平滑结果 → BFS 细色重建 → delta 分析 → 可视化

流程:
  smooth 结果 → 帧0独立匹配 → BFS传播 → 细色RGB
  → delta压缩对比 → 像素轨迹 → 对比图/视频
"""
import cv2, numpy as np, os, sys, zlib

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "..", "..", ".."))  # test/end/
sys.path.insert(0, os.path.join(BASE, "..", ".."))        # test/end/branch/

from motion.config import W, H, SCENE_KF_THRESHOLD


# ═══════════════════════════════════════════════════════════
#  BFS 细色重建
# ═══════════════════════════════════════════════════════════

def reconstruct_fine(smooth_result):
    """
    从平滑后的粗簇图重建细色帧。

    Args:
        smooth_result: smooth.smooth_sequence() 的返回值

    Returns:
        smooth_fine_rgbs: list of (H,W,3) uint8  重建细色帧
        orig_fine_rgbs:   list of (H,W,3) uint8  原始细色帧
        orig_coarse_rgbs: list of (H,W,3) uint8  原始粗色帧
    """
    fine_pal = smooth_result["fine_pal"]
    coarse_pal = smooth_result["coarse_pal"]
    fine_to_coarse = smooth_result["fine_to_coarse"]
    frame_fine_idx = smooth_result["frame_fine_idx"]
    orig_coarse = smooth_result["orig_coarse"]
    smoothed = smooth_result["smoothed_coarse"]
    frames_data = smooth_result["frames_data"]
    start = smooth_result["start"]

    C = len(coarse_pal)
    N = len(frame_fine_idx)

    # 每个粗簇包含哪些细色
    coarse_to_fines = [[] for _ in range(C)]
    for fine_idx, cid in enumerate(fine_to_coarse):
        coarse_to_fines[cid].append(fine_idx)
    coarse_fine_indices = [np.array(indices, dtype=np.int32) for indices in coarse_to_fines]
    coarse_fine_colors = [fine_pal[indices] for indices in coarse_fine_indices]

    # ── 原始 RGB 帧 ──
    orig_coarse_rgbs = []
    orig_fine_rgbs = []
    for i in range(N):
        cid = orig_coarse[i].astype(np.int32)
        rgb_c = coarse_pal[cid.ravel()].reshape(H, W, 3).astype(np.uint8)
        orig_coarse_rgbs.append(rgb_c)
        gidx = frame_fine_idx[i]
        rgb_f = fine_pal[gidx].reshape(H, W, 3).astype(np.uint8)
        orig_fine_rgbs.append(rgb_f)

    # ── BFS 重建 ──
    print("细色重建 (逐帧 BFS 传播)...")

    smooth_fine_idx = np.zeros((N, H * W), dtype=np.int32)
    smooth_fine_rgbs = []

    # 帧 0: 独立匹配
    print("  帧0 (独立匹配)...")
    gf0 = frame_fine_idx[0]
    s0 = np.clip(np.round(smoothed[0]), 0, C - 1).astype(np.int32).ravel()
    for px in range(H * W):
        orig_fine = gf0[px]
        target_c = s0[px]
        if fine_to_coarse[orig_fine] == target_c:
            smooth_fine_idx[0, px] = orig_fine
        else:
            cand = coarse_fine_indices[target_c]
            if len(cand) == 0:
                smooth_fine_idx[0, px] = orig_fine
            else:
                oc = fine_pal[orig_fine].astype(np.int16)
                dd = np.sum(np.abs(fine_pal[cand].astype(np.int16) - oc), axis=1)
                smooth_fine_idx[0, px] = cand[int(np.argmin(dd))]
    rgb0 = fine_pal[smooth_fine_idx[0]].reshape(H, W, 3).astype(np.uint8)
    smooth_fine_rgbs.append(rgb0)

    # 帧 1+: BFS 传播
    for i in range(1, N):
        prev_c = np.round(smoothed[i - 1]).astype(np.int32).ravel()
        cur_c = np.round(smoothed[i]).astype(np.int32).ravel()
        change_mask = (cur_c != prev_c)

        cur_fine = smooth_fine_idx[i - 1].copy()
        n_changed = int(change_mask.sum())

        if n_changed > 0:
            chg = change_mask.reshape(H, W).astype(bool)
            known = ~chg

            # 迭代 BFS
            while True:
                ys, xs = np.where(chg)
                if len(ys) == 0:
                    break

                resolved = np.zeros(len(ys), dtype=bool)
                for j, (y, x) in enumerate(zip(ys, xs)):
                    px = y * W + x
                    tc = cur_c[px]
                    colors = []
                    for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < H and 0 <= nx < W and known[ny, nx]:
                            colors.append(fine_pal[cur_fine[ny * W + nx]].astype(np.int16))
                    if colors:
                        avg = np.mean(colors, axis=0).astype(np.int16)
                        cand = coarse_fine_indices[tc]
                        if len(cand) > 0:
                            dd = np.sum(np.abs(fine_pal[cand].astype(np.int16) - avg), axis=1)
                            cur_fine[px] = cand[int(np.argmin(dd))]
                        resolved[j] = True

                if not resolved.any():
                    break

                ry, rx = ys[resolved], xs[resolved]
                known[ry, rx] = True
                chg[ry, rx] = False

            # 孤立像素回退
            if chg.any():
                for y, x in zip(*np.where(chg)):
                    px = y * W + x
                    tc = cur_c[px]
                    prev_color = fine_pal[smooth_fine_idx[i - 1, px]]
                    cand = coarse_fine_indices[tc]
                    if len(cand) > 0:
                        dd = np.sum(np.abs(fine_pal[cand].astype(np.int16)
                                           - prev_color.astype(np.int16)), axis=1)
                        cur_fine[px] = cand[int(np.argmin(dd))]
                    else:
                        cur_fine[px] = smooth_fine_idx[i - 1, px]

        smooth_fine_idx[i] = cur_fine
        rgb = fine_pal[cur_fine].reshape(H, W, 3).astype(np.uint8)
        smooth_fine_rgbs.append(rgb)

        if i < 3 or i >= N - 2 or n_changed > H * W * 0.1:
            print(f"  frame{start + i}: 变化像素={n_changed}/{H * W} ({n_changed * 100 / (H * W):.1f}%)")

    return smooth_fine_rgbs, orig_fine_rgbs, orig_coarse_rgbs


# ═══════════════════════════════════════════════════════════
#  Delta 分析
# ═══════════════════════════════════════════════════════════

def analyze_deltas(orig_coarse, smoothed_coarse, kf_thresh=SCENE_KF_THRESHOLD):
    """
    对比原始和平滑后的 delta 压缩率。

    Returns:
        delta_report: {
            "orig_zlib": [bytes_per_delta, ...],
            "smooth_zlib": [bytes_per_delta, ...],
            "orig_kf_count": int,
            "smooth_kf_count": int,
            "savings_pct": float,
        }
    """
    def _compute(cube):
        prev = cube[0].astype(np.int32)
        zlibs = []
        for i in range(1, cube.shape[0]):
            cur = cube[i].astype(np.int32)
            diff_mask = (cur != prev)
            changed = cur[diff_mask]
            z = len(zlib.compress(changed.tobytes()))
            zlibs.append(z)
            prev = cur
        return zlibs

    orig_z = _compute(orig_coarse.round().astype(np.int32))
    smooth_z = _compute(smoothed_coarse.round().astype(np.int32))

    orig_kf = sum(1 for z in orig_z if z >= kf_thresh)
    smooth_kf = sum(1 for z in smooth_z if z >= kf_thresh)
    savings = (1 - sum(smooth_z) / sum(orig_z)) * 100

    print(f"\nDelta 对比:")
    print(f"  原始总 zlib: {sum(orig_z)}B")
    print(f"  平滑后总 zlib: {sum(smooth_z)}B")
    print(f"  节省: {savings:.1f}%")
    print(f"  超过 KF 阈值: 原={orig_kf}/{len(orig_z)}  平滑={smooth_kf}/{len(smooth_z)}")

    return {
        "orig_zlib": orig_z,
        "smooth_zlib": smooth_z,
        "orig_kf_count": orig_kf,
        "smooth_kf_count": smooth_kf,
        "savings_pct": savings,
    }


# ═══════════════════════════════════════════════════════════
#  可视化
# ═══════════════════════════════════════════════════════════

def save_compare_frames(orig_fine_rgbs, smooth_fine_rgbs, start, out_dir):
    """
    生成三面板对比图：原始细色 | 重建细色 | 差值热力图
    """
    os.makedirs(out_dir, exist_ok=True)
    print("保存对比图...")

    for i in range(len(orig_fine_rgbs)):
        fn = start + i

        diff = np.abs(orig_fine_rgbs[i].astype(np.int16)
                      - smooth_fine_rgbs[i].astype(np.int16)).max(axis=2)
        heat = np.clip(diff * 4, 0, 255).astype(np.uint8)
        heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_JET),
                                cv2.COLOR_BGR2RGB)

        grid = np.zeros((H, W * 3, 3), dtype=np.uint8)
        grid[:, :W] = orig_fine_rgbs[i]
        grid[:, W:2 * W] = smooth_fine_rgbs[i]
        grid[:, 2 * W:] = heat_rgb

        cv2.putText(grid, f"OrigFine {fn}", (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(grid, f"ReconFine {fn} (BFS)", (W + 5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(grid, "Diff x4", (2 * W + 5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        cv2.imwrite(os.path.join(out_dir, f"compare_{fn:04d}.png"),
                    cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    print(f"  已保存 {len(orig_fine_rgbs)} 帧对比图到 {out_dir}/")


def synthesize_videos(orig_fine_rgbs, smooth_fine_rgbs, start, out_dir, fps=24):
    """合成对比视频 + 原版视频 + 平滑版视频"""
    # 需要对比图文件存在
    print("合成视频...")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    out_cmp = cv2.VideoWriter(os.path.join(out_dir, "compare_smooth.mp4"),
                              fourcc, fps, (W * 3, H))
    out_orig = cv2.VideoWriter(os.path.join(out_dir, "original.mp4"),
                               fourcc, fps, (W, H))
    out_smooth = cv2.VideoWriter(os.path.join(out_dir, "smooth.mp4"),
                                 fourcc, fps, (W, H))

    for i in range(len(orig_fine_rgbs)):
        fn = start + i
        img_cmp = cv2.imread(os.path.join(out_dir, f"compare_{fn:04d}.png"))
        if img_cmp is not None:
            out_cmp.write(img_cmp)

        orig_bgr = cv2.cvtColor(orig_fine_rgbs[i], cv2.COLOR_RGB2BGR)
        out_orig.write(orig_bgr)

        smooth_bgr = cv2.cvtColor(smooth_fine_rgbs[i], cv2.COLOR_RGB2BGR)
        out_smooth.write(smooth_bgr)

    out_cmp.release()
    out_orig.release()
    out_smooth.release()
    print(f"  对比视频: compare_smooth.mp4")
    print(f"  原版视频: original.mp4")
    print(f"  平滑视频: smooth.mp4")


# ═══════════════════════════════════════════════════════════
#  入口
# ═══════════════════════════════════════════════════════════

def run_scene(start=1, end=60, out_dir=None):
    """
    完整 scene 流程：平滑 → 重建 → 分析 → 可视化。
    """
    from motion.scene.smooth import smooth_sequence

    if out_dir is None:
        out_dir = os.path.join(BASE, "..", "..", "output", f"scene_{start}_{end}")
    os.makedirs(out_dir, exist_ok=True)

    # 1. 平滑
    result = smooth_sequence(start, end)

    # 2. BFS 重建
    smooth_fine_rgbs, orig_fine_rgbs, orig_coarse_rgbs = reconstruct_fine(result)

    # 3. Delta 分析
    delta_report = analyze_deltas(result["orig_coarse"], result["smoothed_coarse"])

    # 4. 保存 delta 报告
    with open(os.path.join(out_dir, "delta_comparison.txt"), "w", encoding="utf-8") as f:
        f.write(f"{'过渡':>8} {'原始zlib':>10} {'平滑zlib':>10}\n")
        f.write("-" * 32 + "\n")
        for i in range(len(delta_report["orig_zlib"])):
            fn = start + i
            f.write(f"{fn:>4}→{fn + 1:<4} {delta_report['orig_zlib'][i]:>9}B "
                    f"{delta_report['smooth_zlib'][i]:>9}B\n")
        f.write("-" * 32 + "\n")
        f.write(f"原始总 zlib: {sum(delta_report['orig_zlib'])}B\n")
        f.write(f"平滑后总 zlib: {sum(delta_report['smooth_zlib'])}B\n")
        f.write(f"节省: {delta_report['savings_pct']:.1f}%\n")
        f.write(f"原始 KF 触发: {delta_report['orig_kf_count']}/{len(delta_report['orig_zlib'])}\n")
        f.write(f"平滑后 KF 触发: {delta_report['smooth_kf_count']}/{len(delta_report['smooth_zlib'])}\n")

    # 5. 保存帧轨迹分析
    with open(os.path.join(out_dir, "trajectory.txt"), "w", encoding="utf-8") as f:
        for (py, px) in [(84, 175), (90, 160), (50, 100), (120, 200)]:
            orig_traj = result["orig_coarse"][:, py, px].round().astype(np.int32)
            smooth_traj = result["smoothed_coarse"][:, py, px].round().astype(np.int32)
            orig_changes = int(np.sum(np.abs(np.diff(orig_traj)) > 0))
            smooth_changes = int(np.sum(np.abs(np.diff(smooth_traj)) > 0))

            f.write(f"\n像素 @ ({py},{px}):\n")
            f.write(f"{'帧':>6} {'原始ID':>8} {'平滑ID':>8}\n")
            f.write("-" * 24 + "\n")
            for i in range(len(orig_traj)):
                f.write(f"{start + i:>6} {orig_traj[i]:>8} {smooth_traj[i]:>8}\n")
            f.write(f"原始总变化: {orig_changes}\n")
            f.write(f"平滑总变化: {smooth_changes}\n")
            f.write(f"节省: {(1 - smooth_changes / orig_changes) * 100:.1f}%\n")

    # 6. 可视化
    save_compare_frames(orig_fine_rgbs, smooth_fine_rgbs, start, out_dir)
    synthesize_videos(orig_fine_rgbs, smooth_fine_rgbs, start, out_dir)

    print(f"\n完成! 输出在 {out_dir}/")
    return result, delta_report
