import torch
import torch.nn as nn
import torch.nn.functional as F

class SubpixelPostProcess(nn.Module):
    """
    亚像素后处理模块
    核心功能：
    1. 3×3窗口二次多项式拟合，细化位移值到亚像素级
    2. 高斯滤波去噪，消除弱纹理区的位移噪声
    """
    def __init__(self, post_config: dict):
        """
        :param post_config: 字典，包含：
            - subpixel_window: 亚像素插值窗口（建议3）
            - gaussian_sigma: 高斯滤波σ（建议1.0）
        """
        super().__init__()
        self.subpixel_window = post_config.get("subpixel_window", 3)
        self.gaussian_sigma = post_config.get("gaussian_sigma", 1.0)
        self.half_window = self.subpixel_window // 2

        # 预生成高斯滤波核（可学习，也可固定）
        self.gaussian_kernel = self._create_gaussian_kernel()

    def _create_gaussian_kernel(self) -> torch.Tensor:
        """生成5×5高斯滤波核（适配位移图去噪）"""
        kernel_size = 5
        half_size = kernel_size // 2
        x = torch.arange(-half_size, half_size + 1, dtype=torch.float32)
        y = torch.arange(-half_size, half_size + 1, dtype=torch.float32)
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2 * self.gaussian_sigma**2))
        kernel = kernel / kernel.sum()  # 归一化
        return kernel.unsqueeze(0).unsqueeze(0)  # [1,1,5,5]

    def subpixel_interpolation(self, disp: torch.Tensor) -> torch.Tensor:
        """
        亚像素插值：3×3窗口二次多项式拟合，细化位移值
        :param disp: 位移张量，shape=[B, 2, H, W]
        :return: 亚像素位移张量，shape=[B, 2, H, W]
        """
        B, C, H, W = disp.shape
        disp_subpixel = disp.clone()
        
        # 填充位移图（避免边缘越界）
        disp_padded = F.pad(disp, [self.half_window]*4, mode="replicate")
        
        # 二次多项式拟合的x坐标（-1,0,1）
        dx = torch.tensor([-1, 0, 1], dtype=disp.dtype, device=disp.device)
        dy = torch.tensor([-1, 0, 1], dtype=disp.dtype, device=disp.device)
        
        for b in range(B):
            for c in range(C):  # Δx/Δy通道
                for h in range(H):
                    for w in range(W):
                        # 提取3×3窗口的位移值
                        window = disp_padded[b, c, h:h+3, w:w+3]  # [3,3]
                        if window.numel() < 9:
                            continue
                        
                        # 二次多项式拟合x方向
                        coeff_x = torch.polyfit(dx, window[:, 1], 2)  # 拟合水平方向
                        x_sub = -coeff_x[1] / (2 * coeff_x[0])  # 极值点（亚像素偏移）
                        # 二次多项式拟合y方向
                        coeff_y = torch.polyfit(dy, window[1, :], 2)  # 拟合垂直方向
                        y_sub = -coeff_y[1] / (2 * coeff_y[0])  # 极值点（亚像素偏移）
                        
                        # 更新亚像素位移值
                        disp_subpixel[b, c, h, w] += (x_sub + y_sub) / 2
        
        return disp_subpixel

    def gaussian_smooth(self, disp: torch.Tensor) -> torch.Tensor:
        """
        高斯滤波平滑位移图，消除弱纹理区的噪声
        :param disp: 位移张量，shape=[B, 2, H, W]
        :return: 平滑后的位移张量，shape=[B, 2, H, W]
        """
        # 扩展核维度以适配2通道（Δx/Δy）
        kernel = self.gaussian_kernel.to(disp.device).repeat(2, 1, 1, 1)
        # 分组卷积：每个通道独立滤波
        disp_smoothed = F.conv2d(
            disp, kernel, padding=2, groups=2
        )
        return disp_smoothed

    def forward(self, disp: torch.Tensor) -> torch.Tensor:
        """
        前向传播：位移图 → 亚像素细化 + 高斯平滑
        :param disp: 位移张量，shape=[B, 2, H, W]（特征像素单位）
        :return: 亚像素位移张量，shape=[B, 2, H, W]
        """
        # 1. 亚像素插值细化
        disp_sub = self.subpixel_interpolation(disp)
        # 2. 高斯滤波去噪
        disp_smooth = self.gaussian_smooth(disp_sub)
        return disp_smooth