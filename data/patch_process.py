import cv2
import numpy as np
import os
from typing import List, Tuple, Optional
from .augment import weak_texture_augment

def train_patchify(
    img_path: str,
    patch_size: int = 640,
    overlap: int = 64,
    downsample_scale: int = 4,
    weak_texture_strength: float = 0.8,
    max_patches_per_img: int = 32,
    random_seed: int = None
) -> List[np.ndarray]:
    """
    从原始大图切分训练块，并增强弱纹理
    :param img_path: 大图路径（5120×5120灰度图）
    :param patch_size: 单块尺寸（640）
    :param overlap: 重叠像素（64）
    :param downsample_scale: 下采样倍数（4→160×160）
    :param weak_texture_strength: 弱纹理增强强度
    :param max_patches_per_img: 每张图最多切分块数（避免数据冗余）
    :param random_seed: 随机种子
    :return: 训练块列表（160×160灰度图）
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    
    # 加载大图（灰度图）
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"图片加载失败：{img_path}")
    h, w = img.shape[:2]
    if h != 5120 or w != 5120:
        # 缩放至5120×5120（适配统一尺寸）
        img = cv2.resize(img, (5120, 5120), interpolation=cv2.INTER_LINEAR)
    
    patches = []
    step = patch_size - overlap
    
    # 生成随机切分坐标（避免固定位置，提升泛化性）
    y_coords = list(range(0, h - patch_size + 1, step))
    x_coords = list(range(0, w - patch_size + 1, step))
    np.random.shuffle(y_coords)
    np.random.shuffle(x_coords)
    
    # 逐块切分
    count = 0
    for y in y_coords:
        if count >= max_patches_per_img:
            break
        for x in x_coords:
            if count >= max_patches_per_img:
                break
            # 提取块
            patch = img[y:y+patch_size, x:x+patch_size]
            # 下采样（640→160）
            patch_down = cv2.resize(patch, (patch_size//downsample_scale, patch_size//downsample_scale), interpolation=cv2.INTER_LINEAR)
            # 弱纹理增强
            patch_weak = weak_texture_augment(patch_down, strength=weak_texture_strength, random_seed=random_seed)
            patches.append(patch_weak)
            count += 1
    
    return patches

def generate_synthetic_weak_texture(
    num_samples: int = 1000,
    patch_size: int = 160,
    texture_types: List[str] = ["concrete", "wall", "asphalt"],
    save_dir: str = "./data/synthetic_weak_texture",
    random_seed: int = 42
) -> None:
    """
    生成合成弱纹理样本（补充真实数据不足）
    :param num_samples: 生成样本数
    :param patch_size: 样本尺寸（160）
    :param texture_types: 弱纹理类型（混凝土/墙面/沥青）
    :param save_dir: 保存目录
    :param random_seed: 随机种子
    """
    np.random.seed(random_seed)
    os.makedirs(save_dir, exist_ok=True)
    
    for idx in range(num_samples):
        # 随机选择纹理类型
        texture_type = np.random.choice(texture_types)
        
        # 生成基础弱纹理
        if texture_type == "concrete":
            # 混凝土纹理：低对比度+轻微纹理
            img = np.random.uniform(100, 150, (patch_size, patch_size))  # 基础灰度
            img = cv2.GaussianBlur(img, (7,7), sigmaX=2.0)  # 模糊
        elif texture_type == "wall":
            # 墙面纹理：更平滑
            img = np.random.uniform(120, 140, (patch_size, patch_size))
            img = cv2.GaussianBlur(img, (9,9), sigmaX=3.0)
        elif texture_type == "asphalt":
            # 沥青纹理：轻微颗粒感
            img = np.random.uniform(80, 120, (patch_size, patch_size))
            noise = np.random.normal(0, 3, (patch_size, patch_size))
            img = img + noise
        
        # 像素值裁剪+类型转换
        img = np.clip(img, 0, 255).astype(np.uint8)
        
        # 保存样本
        save_path = os.path.join(save_dir, f"weak_texture_{texture_type}_{idx:04d}.png")
        cv2.imwrite(save_path, img)
    
    print(f"✅ 合成弱纹理样本生成完成：{num_samples}个 → {save_dir}")

# 测试用例
if __name__ == "__main__":
    # 生成合成弱纹理样本
    generate_synthetic_weak_texture(num_samples=100, save_dir="./test_synthetic")
    
    # 测试大图分块（需替换为真实大图路径）
    # patches = train_patchify("large_img.png", max_patches_per_img=10)
    # print(f"切分块数：{len(patches)} | 单块尺寸：{patches[0].shape}")