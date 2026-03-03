import cv2
import numpy as np
import torch
from typing import Tuple, Union

def generate_micro_displacement(
    ref_img: np.ndarray,
    min_disp: float = 1.0,
    max_disp: float = 8.0,
    random_seed: int = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成微小位移的目标图 + 真实位移图（gt_disp）
    :param ref_img: 参考图块（H,W）灰度图，如160×160
    :param min_disp: 最小微小位移（像素）
    :param max_disp: 最大微小位移（像素）
    :param random_seed: 随机种子（可选）
    :return:
        - tgt_img: 带微小位移的目标图（H,W）
        - gt_disp: 真实位移图（H,W,2），Δx/Δy（亚像素级）
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    
    h, w = ref_img.shape[:2]
    # 1. 随机生成全局微小位移（±min_disp~±max_disp）
    dx = np.random.uniform(-max_disp, max_disp)
    dy = np.random.uniform(-max_disp, max_disp)
    # 限制最小位移
    dx = dx if abs(dx) >= min_disp else np.sign(dx) * min_disp
    dy = dy if abs(dy) >= min_disp else np.sign(dy) * min_disp
    
    # 2. 生成仿射变换矩阵（实现亚像素位移）
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    tgt_img = cv2.warpAffine(
        ref_img, M, (w, h),
        flags=cv2.INTER_CUBIC,  # 双三次插值保证亚像素精度
        borderMode=cv2.BORDER_REPLICATE  # 边缘填充（避免黑边）
    )
    
    # 3. 生成真实位移图（所有像素位移相同，模拟建筑整体微小位移）
    gt_disp = np.ones((h, w, 2), dtype=np.float32)
    gt_disp[..., 0] = dx  # Δx
    gt_disp[..., 1] = dy  # Δy
    
    return tgt_img, gt_disp

def weak_texture_augment(
    img: np.ndarray,
    strength: float = 0.8,
    random_seed: int = None
) -> np.ndarray:
    """
    弱纹理增强：模拟建筑墙面/混凝土的弱纹理场景
    核心操作：降低对比度 + 高斯模糊 + 轻微噪声
    :param img: 输入图片（H,W）灰度图
    :param strength: 增强强度（0~1，1为最强）
    :param random_seed: 随机种子
    :return: 弱纹理增强后的图片
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    img_aug = img.copy().astype(np.float32)
    
    # 1. 降低对比度（核心弱纹理操作）
    contrast = 1.0 - strength * 0.7  # 对比度降至0.3~1.0
    img_aug = img_aug * contrast + 127 * (1 - contrast)
    
    # 2. 高斯模糊（模拟弱纹理的平滑特性）
    blur_kernel = int(3 + strength * 4)  # 核尺寸3~7
    blur_kernel = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1  # 保证奇数
    img_aug = cv2.GaussianBlur(img_aug, (blur_kernel, blur_kernel), sigmaX=strength * 1.5)
    
    # 3. 添加轻微高斯噪声（模拟真实场景噪声）
    noise = np.random.normal(0, strength * 5, img_aug.shape)
    img_aug = img_aug + noise
    
    # 4. 像素值裁剪（0~255）
    img_aug = np.clip(img_aug, 0, 255).astype(np.uint8)
    
    return img_aug

def random_brightness_jitter(
    img: np.ndarray,
    brightness_range: Tuple[float, float] = (0.95, 1.05),
    random_seed: int = None
) -> np.ndarray:
    """
    随机亮度扰动（模拟光照变化）
    :param img: 输入图片（H,W）灰度图
    :param brightness_range: 亮度缩放范围（0.95~1.05）
    :param random_seed: 随机种子
    :return: 亮度扰动后的图片
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    img_aug = img.copy().astype(np.float32)
    
    # 随机亮度因子
    brightness = np.random.uniform(brightness_range[0], brightness_range[1])
    img_aug = img_aug * brightness
    
    # 像素值裁剪
    img_aug = np.clip(img_aug, 0, 255).astype(np.uint8)
    
    return img_aug

def downsample_disp(
    disp: np.ndarray,
    scale: int = 4,
    interpolation: int = cv2.INTER_LINEAR
) -> np.ndarray:
    """
    位移图下采样（160×160→40×40，匹配模型输出尺寸）
    :param disp: 原始位移图（H,W,2）
    :param scale: 下采样倍数（4）
    :param interpolation: 插值方式
    :return: 下采样后的位移图（H//scale, W//scale, 2）
    """
    h, w = disp.shape[:2]
    new_h, new_w = h // scale, w // scale
    # 分别下采样Δx和Δy通道
    disp_down = np.zeros((new_h, new_w, 2), dtype=np.float32)
    disp_down[..., 0] = cv2.resize(disp[..., 0], (new_w, new_h), interpolation=interpolation)
    disp_down[..., 1] = cv2.resize(disp[..., 1], (new_w, new_h), interpolation=interpolation)
    return disp_down

# 测试用例
if __name__ == "__main__":
    # 模拟160×160灰度图
    ref_img = np.random.randint(0, 255, (160, 160), dtype=np.uint8)
    
    # 微小位移生成
    tgt_img, gt_disp = generate_micro_displacement(ref_img, min_disp=1, max_disp=8)
    print(f"微小位移生成：Δx={gt_disp[0,0,0]:.2f}, Δy={gt_disp[0,0,1]:.2f}")
    
    # 弱纹理增强
    weak_img = weak_texture_augment(ref_img, strength=0.8)
    print(f"弱纹理增强后像素均值：{np.mean(weak_img):.2f}")
    
    # 位移图下采样
    gt_disp_down = downsample_disp(gt_disp, scale=4)
    print(f"位移图下采样：{gt_disp.shape} → {gt_disp_down.shape}")