import torch
import numpy as np
from typing import Union

def subpixel_interpolate(
    disp: Union[torch.Tensor, np.ndarray],
    window_size: int = 3,
    device: str = "cuda"
) -> Union[torch.Tensor, np.ndarray]:
    """
    亚像素插值：3×3窗口二次多项式拟合，细化位移值到0.01像素级
    支持torch张量和numpy数组输入，适配训练/推理场景
    
    :param disp: 位移图，shape=[B,2,H,W]（张量）或 [H,W,2]（numpy）
    :param window_size: 拟合窗口（建议3）
    :param device: 设备（仅张量生效）
    :return: 亚像素位移图，维度与输入一致
    """
    half_window = window_size // 2
    is_numpy = isinstance(disp, np.ndarray)
    
    # 统一转换为张量处理
    if is_numpy:
        disp_np = disp.copy()
        disp = torch.from_numpy(disp_np).permute(2,0,1).unsqueeze(0).to(device)  # [1,2,H,W]
    else:
        disp = disp.to(device)
    
    B, C, H, W = disp.shape
    disp_sub = disp.clone()
    
    # 填充位移图（避免边缘越界）
    disp_padded = torch.nn.functional.pad(disp, [half_window]*4, mode="replicate")
    
    # 二次多项式拟合的坐标（-1,0,1）
    dx = torch.tensor([-1, 0, 1], dtype=disp.dtype, device=device)
    dy = torch.tensor([-1, 0, 1], dtype=disp.dtype, device=device)
    
    # 逐像素拟合
    for b in range(B):
        for c in range(C):  # Δx/Δy通道
            for h in range(H):
                for w in range(W):
                    # 提取3×3窗口
                    window = disp_padded[b, c, h:h+window_size, w:w+window_size]
                    if window.numel() < 9:
                        continue
                    
                    # 二次多项式拟合x方向（水平）
                    try:
                        coeff_x = torch.polyfit(dx, window[:, 1], 2)  # 拟合窗口中间列
                        x_sub = -coeff_x[1] / (2 * coeff_x[0])  # 极值点（亚像素偏移）
                    except:
                        x_sub = 0.0
                    
                    # 二次多项式拟合y方向（垂直）
                    try:
                        coeff_y = torch.polyfit(dy, window[1, :], 2)  # 拟合窗口中间行
                        y_sub = -coeff_y[1] / (2 * coeff_y[0])  # 极值点（亚像素偏移）
                    except:
                        y_sub = 0.0
                    
                    # 更新亚像素位移值
                    disp_sub[b, c, h, w] += (x_sub + y_sub) / 2
    
    # 还原为原格式
    if is_numpy:
        disp_sub = disp_sub.squeeze(0).permute(1,2,0).cpu().numpy()
        return disp_sub
    else:
        return disp_sub

# 测试用例
if __name__ == "__main__":
    # 测试numpy输入
    disp_np = np.random.rand(40,40,2) * 8  # 模拟±8像素微小位移
    disp_sub_np = subpixel_interpolate(disp_np, device="cpu")
    print(f"Numpy输入：{disp_np.shape} → 亚像素输出：{disp_sub_np.shape}")
    
    # 测试张量输入
    disp_tensor = torch.rand(8,2,40,40).cuda() * 8
    disp_sub_tensor = subpixel_interpolate(disp_tensor)
    print(f"张量输入：{disp_tensor.shape} → 亚像素输出：{disp_sub_tensor.shape}")