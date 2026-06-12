"""
RankCNN: 颜色空间中的映射学习器
================================
三流卷积 + GroupNorm → 瓶颈融合 → 3ch rank 输出

核心思想:
  RankCNN 不关心输入数据的语义——它只看到归一化的 (rank_R, rank_G, rank_B) 三通道图。
  给它不同的训练数据，它就学到不同的映射:
    - refine 数据 (原图 rank → 线稿 rank): 跨模态映射
    - extend 数据 (粗色 rank → 细色 rank): 跨粒度映射

参数量: ~651 (不含 sigmoid，连续回归)
"""
import torch
import torch.nn as nn


class RankCNN(nn.Module):
    """三流 4ch + GroupNorm + Kaiming → 3ch out (~651 params)"""
    def __init__(self):
        super().__init__()
        self.r_net = nn.Sequential(
            nn.Conv2d(1, 4, 3, padding=1), nn.GroupNorm(1, 4), nn.ReLU(),
            nn.Conv2d(4, 4, 3, padding=1), nn.GroupNorm(1, 4), nn.ReLU(),
        )
        self.g_net = nn.Sequential(
            nn.Conv2d(1, 4, 3, padding=1), nn.GroupNorm(1, 4), nn.ReLU(),
            nn.Conv2d(4, 4, 3, padding=1), nn.GroupNorm(1, 4), nn.ReLU(),
        )
        self.b_net = nn.Sequential(
            nn.Conv2d(1, 4, 3, padding=1), nn.GroupNorm(1, 4), nn.ReLU(),
            nn.Conv2d(4, 4, 3, padding=1), nn.GroupNorm(1, 4), nn.ReLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(12, 3, 1),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """x: (B, 3, H, W) 归一化 rank 值 (0~1)"""
        r = self.r_net(x[:, 0:1])
        g = self.g_net(x[:, 1:2])
        b = self.b_net(x[:, 2:3])
        return self.fuse(torch.cat([r, g, b], 1))

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())
