import cv2
import numpy as np
import torch
from typing import Tuple, List, Union

def img_normalize(
    img: Union[np.ndarray, torch.Tensor],
    mean: float = 0.5,
    std: float = 0.5,
    to_tensor: bool = False
) -> Union[np.ndarray, torch.Tensor]:
    """
    图片归一化：将像素值从[0,255]映射到[0,1]，再标准化
    :param img: 输入图片（H,W）或（H,W,1）灰度图
    :param mean: 均值
    :param std: 方差
    :param to_tensor: 是否转换为张量（CHW格式）
    :return: 归一化后的图片
    """
    is_tensor = isinstance(img, torch.Tensor)
    
    # 统一转换为numpy处理
    if is_tensor:
        img_np = img.squeeze().cpu().numpy()
    else:
        img_np = img.squeeze().copy()
    
    # 归一化到[0,1]
    img_np = img_np.astype(np.float32) / 255.0
    # 标准化
    img_np = (img_np - mean) / std
    
    # 还原格式
    if to_tensor:
        img_tensor = torch.from_numpy(img_np).unsqueeze(0)  # [1,H,W]
        return img_tensor
    else:
        return img_np[..., np.newaxis]  # [H,W,1]

def img_downsample(
    img: np.ndarray,
    scale: int = 4,
    interpolation: int = cv2.INTER_LINEAR
) -> np.ndarray:
    """
    图片下采样（适配5120×5120大图的分块预处理）
    :param img: 输入图片（H,W）灰度图
    :param scale: 下采样倍数
    :param interpolation: 插值方式（双线性/最近邻）
    :return: 下采样后的图片
    """
    h, w = img.shape[:2]
    new_h, new_w = h // scale, w // scale
    img_down = cv2.resize(img, (new_w, new_h), interpolation=interpolation)
    return img_down

def img_patchify(
    img: np.ndarray,
    patch_size: int = 640,
    overlap: int = 64,
    downsample_scale: int = 4
) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """
    大图分块：将5120×5120图片切分为8×8个重叠块，并下采样
    :param img: 输入大图（H,W）灰度图（5120×5120）
    :param patch_size: 单块尺寸（640）
    :param overlap: 重叠像素（64）
    :param downsample_scale: 下采样倍数（4）
    :return: 分块列表 + 每个块的左上角坐标
    """
    h, w = img.shape[:2]
    patches = []
    coords = []
    
    # 计算分块步数（扣除重叠区）
    step = patch_size - overlap
    
    # 逐行逐列切分
    for y in range(0, h - patch_size + 1, step):
        for x in range(0, w - patch_size + 1, step):
            # 提取块
            patch = img[y:y+patch_size, x:x+patch_size]
            # 下采样（640×640 → 160×160）
            patch_down = img_downsample(patch, scale=downsample_scale)
            # 归一化
            patch_norm = img_normalize(patch_down)
            patches.append(patch_norm)
            coords.append((x, y))
    
    return patches, coords

def img_unpatchify(
    patches: List[np.ndarray],
    coords: List[Tuple[int, int]],
    img_size: Tuple[int, int] = (5120, 5120),
    patch_size: int = 640,
    overlap: int = 64,
    upsample_scale: int = 16  # 40×40特征图 → 640×640块（16倍）
) -> np.ndarray:
    """
    位移图拼接：将分块位移图拼接为全图，重叠区加权融合
    :param patches: 分块位移图列表（每个块：40×40×2）
    :param coords: 每个块的左上角坐标
    :param img_size: 全图尺寸（5120×5120）
    :param patch_size: 单块尺寸（640）
    :param overlap: 重叠像素（64）
    :param upsample_scale: 上采样倍数（40×40 → 640×640）
    :return: 全图位移图（5120×5120×2）
    """
    h, w = img_size
    # 初始化全图位移图和权重图（用于重叠区融合）
    disp_map = np.zeros((h, w, 2), dtype=np.float32)
    weight_map = np.zeros((h, w), dtype=np.float32)
    
    # 逐块拼接
    for idx, (patch, (x, y)) in enumerate(zip(patches, coords)):
        # 上采样到块尺寸（40×40×2 → 640×640×2）
        patch_up = cv2.resize(
            patch, (patch_size, patch_size),
            interpolation=cv2.INTER_CUBIC
        )
        
        # 生成重叠区权重（距离块中心越近，权重越高）
        weight = np.ones((patch_size, patch_size), dtype=np.float32)
        # 重叠区权重衰减（边缘权重=0.5，中心=1.0）
        if overlap > 0:
            # 水平权重
            weight[:, :overlap] = np.linspace(0.5, 1.0, overlap)
            weight[:, -overlap:] = np.linspace(1.0, 0.5, overlap)
            # 垂直权重
            weight[:overlap, :] = np.minimum(weight[:overlap, :], np.linspace(0.5, 1.0, overlap)[:, np.newaxis])
            weight[-overlap:, :] = np.minimum(weight[-overlap:, :], np.linspace(1.0, 0.5, overlap)[:, np.newaxis])
        
        # 拼接到位移图（加权累加）
        disp_map[y:y+patch_size, x:x+patch_size] += patch_up * weight[..., np.newaxis]
        weight_map[y:y+patch_size, x:x+patch_size] += weight
    
    # 归一化权重（避免重叠区值偏大）
    weight_map[weight_map == 0] = 1.0  # 避免除零
    disp_map = disp_map / weight_map[..., np.newaxis]
    
    return disp_map

# 测试用例
if __name__ == "__main__":
    # 模拟5120×5120灰度图
    img = np.random.randint(0, 255, (5120, 5120), dtype=np.uint8)
    
    # 分块测试
    patches, coords = img_patchify(img)
    print(f"分块数量：{len(patches)} | 单块尺寸：{patches[0].shape}")
    
    # 模拟分块位移图（40×40×2）
    disp_patches = [np.random.rand(40,40,2)*8 for _ in patches]
    
    # 拼接测试
    disp_map = img_unpatchify(disp_patches, coords)
    print(f"拼接后全图尺寸：{disp_map.shape}")