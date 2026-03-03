import torch
import torch.nn as nn
import torch.nn.functional as F

class DisplacementLoss(nn.Module):
    """
    位移回归损失函数（适配微小位移+弱纹理）
    总损失 = 0.7*L1回归损失 + 0.2*弱纹理加权损失 + 0.1*位移平滑损失
    """
    def __init__(self, loss_config: dict):
        """
        :param loss_config: 配置字典，包含：
            - reg_weight: 回归损失权重（建议0.7）
            - weak_weight: 弱纹理加权损失权重（建议0.2）
            - smooth_weight: 平滑损失权重（建议0.1）
            - weak_texture_threshold: 弱纹理判定阈值（Canny梯度<20）
            - weak_pixel_weight: 弱纹理像素的损失加权系数（建议2.0）
        """
        super().__init__()
        # 损失权重
        self.reg_weight = loss_config.get("reg_weight", 0.7)
        self.weak_weight = loss_config.get("weak_weight", 0.2)
        self.smooth_weight = loss_config.get("smooth_weight", 0.1)
        # 弱纹理配置
        self.weak_threshold = loss_config.get("weak_texture_threshold", 20.0)
        self.weak_pixel_w = loss_config.get("weak_pixel_weight", 2.0)

    def _l1_regression_loss(self, pred_disp: torch.Tensor, gt_disp: torch.Tensor) -> torch.Tensor:
        """
        核心L1回归损失（对微小位移更鲁棒，抗异常值）
        :param pred_disp: 预测位移图，shape=[B,2,H,W]
        :param gt_disp: 真实位移图，shape=[B,2,H,W]
        :return: L1损失值（标量）
        """
        # 仅计算有效像素（排除全黑/纯白区域，gt_disp=-1为无效）
        valid_mask = (gt_disp != -1).all(dim=1, keepdim=True)  # [B,1,H,W]
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred_disp.device)
        
        # L1损失
        l1_loss = F.l1_loss(
            pred_disp[valid_mask.repeat(1,2,1,1)],
            gt_disp[valid_mask.repeat(1,2,1,1)],
            reduction="mean"
        )
        return l1_loss

    def _weak_texture_weighted_loss(self, pred_disp: torch.Tensor, gt_disp: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        """
        弱纹理加权损失：对弱纹理区域的位移误差赋予更高权重
        :param pred_disp: 预测位移图，shape=[B,2,H,W]
        :param gt_disp: 真实位移图，shape=[B,2,H,W]
        :param img: 参考图块（灰度图），shape=[B,1,H_img,W_img]（需下采样到特征图尺寸）
        :return: 弱纹理加权损失（标量）
        """
        # 1. 下采样图片到特征图尺寸（40×40）
        H_feat, W_feat = pred_disp.shape[2], pred_disp.shape[3]
        img_feat = F.interpolate(img, size=(H_feat, W_feat), mode="bilinear", align_corners=False)
        
        # 2. 计算图像梯度（判定弱纹理：梯度<阈值）
        # Sobel算子计算x/y梯度
        sobel_x = torch.tensor([[-1,0,1], [-2,0,2], [-1,0,1]], dtype=img_feat.dtype, device=img_feat.device).reshape(1,1,3,3)
        sobel_y = torch.tensor([[-1,-2,-1], [0,0,0], [1,2,1]], dtype=img_feat.dtype, device=img_feat.device).reshape(1,1,3,3)
        grad_x = F.conv2d(img_feat, sobel_x, padding=1)
        grad_y = F.conv2d(img_feat, sobel_y, padding=1)
        grad_mag = torch.sqrt(grad_x**2 + grad_y**2)  # 梯度幅值
        
        # 3. 生成弱纹理掩码（梯度<阈值为弱纹理区）
        weak_mask = (grad_mag < self.weak_threshold).float()  # [B,1,H,W]
        # 有效像素掩码（排除gt_disp=-1的区域）
        valid_mask = (gt_disp != -1).all(dim=1, keepdim=True).float()  # [B,1,H,W]
        total_mask = weak_mask * valid_mask
        
        if total_mask.sum() == 0:
            return torch.tensor(0.0, device=pred_disp.device)
        
        # 4. 计算加权L1损失（弱纹理区权重=2，非弱纹理区=1）
        weight = torch.ones_like(weak_mask)
        weight[weak_mask == 1] = self.weak_pixel_w  # 弱纹理区加权
        
        # 逐像素加权L1
        l1_per_pixel = F.l1_loss(pred_disp, gt_disp, reduction="none")  # [B,2,H,W]
        l1_per_pixel = l1_per_pixel.mean(dim=1, keepdim=True)  # 合并x/y通道 [B,1,H,W]
        weighted_loss = (l1_per_pixel * weight * total_mask).sum() / total_mask.sum()
        
        return weighted_loss

    def _displacement_smooth_loss(self, pred_disp: torch.Tensor, gt_disp: torch.Tensor) -> torch.Tensor:
        """
        位移平滑损失：保证建筑位移的空间连续性（无突变）
        :param pred_disp: 预测位移图，shape=[B,2,H,W]
        :param gt_disp: 真实位移图，shape=[B,2,H,W]
        :return: 平滑损失（标量）
        """
        # 有效像素掩码
        valid_mask = (gt_disp != -1).all(dim=1, keepdim=True)  # [B,1,H,W]
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred_disp.device)
        
        # 计算水平/垂直方向的位移梯度
        # 水平梯度（右-左）
        dx_h = pred_disp[:, :, :, 1:] - pred_disp[:, :, :, :-1]
        # 垂直梯度（下-上）
        dx_v = pred_disp[:, :, 1:, :] - pred_disp[:, :, :-1, :]
        
        # 有效掩码的梯度（对齐尺寸）
        mask_h = valid_mask[:, :, :, 1:]
        mask_v = valid_mask[:, :, 1:, :]
        
        # 平滑损失（L1）
        smooth_h = (torch.abs(dx_h) * mask_h.repeat(1,2,1,1)).sum() / (mask_h.sum() + 1e-8)
        smooth_v = (torch.abs(dx_v) * mask_v.repeat(1,2,1,1)).sum() / (mask_v.sum() + 1e-8)
        smooth_loss = (smooth_h + smooth_v) / 2
        
        return smooth_loss

    def forward(self, pred_disp: torch.Tensor, gt_disp: torch.Tensor, img: torch.Tensor) -> dict:
        """
        前向传播：计算总损失及各分项损失
        :param pred_disp: 预测位移图，shape=[B,2,H,W]
        :param gt_disp: 真实位移图，shape=[B,2,H,W]
        :param img: 参考图块，shape=[B,1,H_img,W_img]
        :return: 损失字典 {total_loss, reg_loss, weak_loss, smooth_loss}
        """
        # 1. 计算各分项损失
        reg_loss = self._l1_regression_loss(pred_disp, gt_disp)
        weak_loss = self._weak_texture_weighted_loss(pred_disp, gt_disp, img)
        smooth_loss = self._displacement_smooth_loss(pred_disp, gt_disp)
        
        # 2. 总损失
        total_loss = self.reg_weight * reg_loss + self.weak_weight * weak_loss + self.smooth_weight * smooth_loss
        
        # 3. 返回损失字典（方便日志记录）
        loss_dict = {
            "total_loss": total_loss,
            "reg_loss": reg_loss,
            "weak_loss": weak_loss,
            "smooth_loss": smooth_loss
        }
        return loss_dict