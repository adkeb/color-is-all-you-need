"""
Motion 配置
===========
位于 test/end/branch/motion/ 下，
作为 motion/image 和 motion/scene 的共享配置。

命名约定: IMAGE_* → image 专用, SCENE_* → scene 专用, 无前缀 → 两者共享
"""
import os

BASE = os.path.dirname(os.path.abspath(__file__))

# ═══════════════════════════════════════════════════════════
#  基本路径
# ═══════════════════════════════════════════════════════════
FRAMES_DIR = os.path.join(BASE, "frames")       # 帧源
DATA_DIR = os.path.join(BASE, "data")            # 预处理缓存

# ═══════════════════════════════════════════════════════════
#  工作分辨率
# ═══════════════════════════════════════════════════════════
W, H = 320, 180

# ═══════════════════════════════════════════════════════════
#  image — 单层 MeanShift 粗簇
#  从 core 输出的 ~110 色调色板直接聚合为粗簇（一次 MeanShift）
# ═══════════════════════════════════════════════════════════
IMAGE_MS_BANDWIDTH = 10         # MeanShift 带宽, 越大→粗簇越少
IMAGE_MS_RARE_PCT = 10          # 保护色百分比 (0~100), 稀有+高频色不被合并

#  image — 流式决策
IMAGE_KF_THRESHOLD_FACTOR = 1   # Delta 开销 > KF 开销 × 此值 → 升级为 KF
IMAGE_STREAM_MIN_GAP = 3        # KF 最小间隔（帧数）
IMAGE_STREAM_MAX_GAP = 30       # KF 最大间隔, 到期间强制重置

# ═══════════════════════════════════════════════════════════
#  scene — 两层 MeanShift 粗簇
#  先聚细色 (FINE):  跨帧 ~6600 色 → ~500 色
#  再聚粗簇 (COARSE): 对细色再做 MeanShift → ~50 粗色
#  注: IMAGE_MS_BANDWIDTH 和 SCENE_COARSE_BW 角色类似，
#      但 IMAGE 是对单帧 ~110 色聚合，SCENE 是对跨帧 ~500 细色聚合
# ═══════════════════════════════════════════════════════════
SCENE_FINE_BW = 5               # 细色带宽（跨帧合并相似色，越小→细色越多）
SCENE_COARSE_BW = 15            # 粗色带宽（对细色再聚合，必须 > FINE_BW）
SCENE_OSC_THRESH = 5            # 振荡比阈值: 总变化/净位移 > 此值 → 视为振荡
SCENE_KF_THRESHOLD = 18_000     # delta zlib 字节数超过此值 → 视为应触发 KF
