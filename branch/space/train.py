"""
训练 RankCNN — 颜色空间映射学习
==================================
从 space/dataset/ 中读取所有 .npz 训练。
不关心数据来自 refine 还是 extend——都是 (x, y) rank pair。

用法:
  python train.py                          # 默认参数训练
  python train.py --epochs 800 --lr 0.0005
"""
import numpy as np, os, glob, time
import torch, torch.nn as nn
from model import RankCNN

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "dataset")
OUT_DIR = os.path.join(BASE, "train_output")
os.makedirs(OUT_DIR, exist_ok=True)

H, W = 180, 320
BATCH_SIZE = 12
EPOCHS = 1000
LR = 0.001
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

# ── 加载数据 ──
files = sorted(glob.glob(os.path.join(DATA_DIR, "*.npz")))
if not files:
    print(f"错误: {DATA_DIR}/ 为空，请先运行 type/*/dataset.py 生成数据")
    exit(1)
print(f"数据: {len(files)} 帧, 预加载...")
data = [np.load(f) for f in files]
xs = np.stack([d["x"] for d in data]).astype(np.float32)
ys = np.stack([d["y"] for d in data]).astype(np.float32)
print(f"X: {xs.shape}, Y: {ys.shape}")

np.random.seed(42)
perm = np.random.permutation(len(files))
n_train = max(2, int(len(files) * 0.8))
ti, vi = perm[:n_train], perm[n_train:]

model = RankCNN().to(device)
print(f"参数量: {model.n_params} ({model.n_params/1024:.1f}K)")

opt = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.L1Loss()
best_mae = float('inf')
patience = 30
wait = 0
t0 = time.time()

for epoch in range(1, EPOCHS + 1):
    model.train()
    perm_e = torch.randperm(n_train)
    for i in range(0, n_train, BATCH_SIZE):
        idx = perm_e[i:i + BATCH_SIZE]
        x = torch.from_numpy(xs[ti[idx]]).to(device)
        y = torch.from_numpy(ys[ti[idx]]).to(device)
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    if epoch % 5 == 1:
        model.eval()
        with torch.no_grad():
            xv = torch.from_numpy(xs[vi]).to(device)
            yv = torch.from_numpy(ys[vi]).to(device)
            mae = nn.functional.l1_loss(model(xv), yv).item()
        if mae < best_mae:
            best_mae = mae
            wait = 0
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "rankcnn.pt"))
        else:
            wait += 1
        dt = time.time() - t0
        print(f"  e{epoch:3d} MAE={mae:.4f} best={best_mae:.4f} wait={wait} {dt:.0f}s")
        if wait >= patience:
            print(f"  早停 @ epoch {epoch}")
            break

print(f"\n完成! 最佳 MAE={best_mae:.4f} | 参数量: {model.n_params} ({model.n_params/1024:.1f}K) | "
      f"训练时间: {(time.time() - t0) / 60:.1f} 分钟")
