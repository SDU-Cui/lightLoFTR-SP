import torch
import torch.nn as nn
import torch.nn.functional as F

class LocalDisplacementHead(nn.Module):
    """
    局部微小位移匹配头（适配±1~±8像素微小位移）
    核心设计：
    1. 仅在±4特征像素（±16原图像素）窗口内计算互相关，聚焦微小位移
    2. 轻量化注意力（1层Transformer）替代LoFTR的重型注意力
    3. 直接回归位移值（Δx, Δy），无需手动计算匹配对
    """
    def __init__(self, feat_dim: int = 128, window_size: int = 9):
        """
        :param feat_dim: 输入特征维度（需和骨干网络一致）
        :param window_size: 局部匹配窗口大小（建议9，对应±4特征像素）
        """
        super().__init__()
        self.feat_dim = feat_dim
        self.window_size = window_size
        self.half_window = window_size // 2  # 4（±4像素）

        # 局部互相关融合层
        self.corr_fusion = nn.Conv2d(2 * feat_dim, feat_dim, 1, 1)
        # 轻量化自注意力层（仅1层，2个头，适配微小位移的局部对齐）
        self.attention = nn.MultiheadAttention(feat_dim, num_heads=2, batch_first=True)
        # 位移回归层（直接输出Δx, Δy）
        self.regression = nn.Sequential(
            nn.Conv2d(feat_dim, 64, 3, 1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, 1, 1)  # 输出2通道：Δx, Δy（特征像素单位）
        )

    def local_correlation(self, f_ref: torch.Tensor, f_tgt: torch.Tensor) -> torch.Tensor:
        """
        计算局部互相关：对参考图每个特征点，仅计算目标图±4像素窗口内的互相关
        :param f_ref: 参考图特征，shape=[B, C, H, W]（如8,128,40,40）
        :param f_tgt: 目标图特征，shape=[B, C, H, W]
        :return: 局部互相关特征，shape=[B, C, H, W]
        """
        B, C, H, W = f_ref.shape
        
        # 对目标图特征填充窗口（避免边缘越界）
        f_tgt_padded = F.pad(f_tgt, [self.half_window]*4, mode="replicate")
        
        # 预分配互相关结果内存（提升效率）
        corr_map = torch.zeros(B, C, H, W, device=f_ref.device, dtype=f_ref.dtype)
        
        # 逐位置计算局部互相关
        for h in range(H):
            for w in range(W):
                # 提取目标图中对应位置的局部窗口
                tgt_window = f_tgt_padded[:, :, h:h+self.window_size, w:w+self.window_size]  # [B,C,9,9]
                # 计算参考点与窗口内所有点的互相关（点积）
                ref_point = f_ref[:, :, h, w].unsqueeze(-1).unsqueeze(-1)  # [B,C,1,1]
                corr = torch.sum(ref_point * tgt_window, dim=1)  # [B,9,9]
                # 互相关结果池化（降维到C通道）
                corr = F.adaptive_avg_pool2d(corr.unsqueeze(1), (1, 1))  # [B,1,1,1]
                # 填充到互相关特征图
                corr_map[:, :, h, w] = corr.squeeze()
        
        # 融合参考图特征和互相关特征
        corr_feat = self.corr_fusion(torch.cat([f_ref, corr_map], dim=1))
        return corr_feat

    def forward(self, f_ref: torch.Tensor, f_tgt: torch.Tensor) -> torch.Tensor:
        """
        前向传播：输入双图特征 → 输出位移图
        :param f_ref: 参考图特征，shape=[B, C, H, W]
        :param f_tgt: 目标图特征，shape=[B, C, H, W]
        :return: 位移张量，shape=[B, 2, H, W]（Δx, Δy，特征像素单位）
        """
        # 1. 局部互相关计算（聚焦微小位移）
        corr_feat = self.local_correlation(f_ref, f_tgt)
        
        # 2. 轻量化注意力对齐（提升局部匹配精度）
        B, C, H, W = corr_feat.shape
        # 特征展平：[B,C,H,W] → [B,H*W,C]
        feat_flat = corr_feat.flatten(2).permute(0, 2, 1)
        # 自注意力计算
        attn_feat, _ = self.attention(feat_flat, feat_flat, feat_flat)
        # 恢复形状：[B,H*W,C] → [B,C,H,W]
        attn_feat = attn_feat.permute(0, 2, 1).reshape(B, C, H, W)
        
        # 3. 直接回归位移值（特征像素单位）
        displacement = self.regression(attn_feat)
        
        return displacement

    def _init_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.MultiheadAttention):
                nn.init.xavier_uniform_(m.in_proj_weight)
                if m.in_proj_bias is not None:
                    nn.init.constant_(m.in_proj_bias, 0)