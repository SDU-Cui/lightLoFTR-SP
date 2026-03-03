import os
import numpy as np
import torch
import cv2
from torch.utils.data import Dataset
from typing import List, Dict, Tuple, Optional
from .augment import generate_micro_displacement, random_brightness_jitter, downsample_disp
from .patch_process import train_patchify
from utils.image_utils import img_normalize

class MicroDisplacementDataset(Dataset):
    """
    微小位移数据集（适配LightLoFTR-SP训练）
    支持：
    1. 真实建筑大图分块
    2. 合成弱纹理样本
    3. 自动生成微小位移成对样本
    """
    def __init__(
        self,
        config: Dict,
        is_train: bool = True,
        data_root: str = "./data/eth3d_train",
        synthetic_root: str = "./data/synthetic_weak_texture"
    ):
        """
        :param config: 全局配置字典（从yaml加载）
        :param is_train: 是否训练集（True=训练，False=验证）
        :param data_root: 真实数据根目录（存放5120×5120大图）
        :param synthetic_root: 合成弱纹理样本根目录
        """
        self.config = config
        self.is_train = is_train
        self.data_root = data_root
        self.synthetic_root = synthetic_root
        
        # 配置参数
        self.patch_size = config["data"]["patch_size"]
        self.overlap = config["data"]["overlap"]
        self.downsample_scale = self.patch_size // 40  # 640//40=16 → 特征尺寸40×40
        self.min_disp = config["data"]["displacement_range"][0]
        self.max_disp = config["data"]["displacement_range"][1]
        self.weak_texture_strength = config["data"]["data_aug"]["weak_texture_strength"]
        self.brightness_jitter = config["data"]["data_aug"]["brightness_jitter"]
        
        # 初始化临时目录（训练/验证分开）
        self.temp_dir = f"./data/temp_{'train' if is_train else 'val'}"
        os.makedirs(self.temp_dir, exist_ok=True)
        # 随机种子
        self.seed = config["base"]["seed"]        
        # 加载样本列表
        self.samples = self._load_samples()
        np.random.seed(self.seed)
        
        print(f"✅ 数据集加载完成 | 类型：{'训练集' if is_train else '验证集'} | 样本数：{len(self.samples)}")

    def _load_samples(self) -> List[str]:
        """加载样本列表（真实块+合成块）"""
        samples = []
        img_ext = [".png", ".jpg", ".jpeg", ".tif"]
        
        # 1. 递归加载真实建筑大图（遍历所有子文件夹）
        if os.path.exists(self.data_root):
            # 递归遍历所有子目录，获取所有图片路径
            large_imgs = []
            for root, dirs, files in os.walk(self.data_root):
                for f in files:
                    if os.path.splitext(f)[1].lower() in img_ext:
                        large_imgs.append(os.path.join(root, f))
            
            # 切分块（训练集多切，验证集少切）
            max_patches = 32 if self.is_train else 8
            for img_path in large_imgs:
                patches = train_patchify(
                    img_path,
                    patch_size=self.patch_size,
                    overlap=self.overlap,
                    weak_texture_strength=self.weak_texture_strength,
                    max_patches_per_img=max_patches,
                    random_seed=self.seed
                )
                # 保存切分后的块到临时目录
                img_basename = os.path.splitext(os.path.basename(img_path))[0]
                # 保留子文件夹路径特征，避免不同目录下同名文件冲突
                rel_path = os.path.relpath(img_path, self.data_root)
                rel_dir = os.path.dirname(rel_path)
                temp_subdir = os.path.join(self.temp_dir, rel_dir)
                os.makedirs(temp_subdir, exist_ok=True)
                
                for idx, patch in enumerate(patches):
                    patch_filename = f"{img_basename}_patch{idx}.png"
                    patch_path = os.path.join(temp_subdir, patch_filename)
                    cv2.imwrite(patch_path, patch)
                    samples.append(patch_path)
        
        # 2. 加载合成弱纹理样本（补充训练数据）
        if self.is_train and os.path.exists(self.synthetic_root):
            synthetic_imgs = []
            # 同样递归遍历合成样本的子文件夹
            for root, dirs, files in os.walk(self.synthetic_root):
                for f in files:
                    if os.path.splitext(f)[1].lower() in [".png", ".jpg"]:
                        synthetic_imgs.append(os.path.join(root, f))
            samples.extend(synthetic_imgs)
        
        # 去重+随机打乱
        samples = list(set(samples))
        np.random.shuffle(samples)
        
        # 验证集样本数限制（避免验证过久）
        if not self.is_train and len(samples) > 1000:
            samples = samples[:1000]
        
        return samples

    def __len__(self) -> int:
        """数据集长度"""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取单样本：返回参考块、目标块、真实位移图
        :param idx: 样本索引
        :return: 字典包含：
            - ref_patch: [1, 160, 160] 归一化参考块
            - tgt_patch: [1, 160, 160] 归一化目标块
            - gt_disp: [2, 40, 40] 真实位移图（特征尺寸）
        """
        # 加载参考块
        patch_path = self.samples[idx]
        ref_img = cv2.imread(patch_path, cv2.IMREAD_GRAYSCALE)
        if ref_img is None:
            # 加载失败时返回随机块（避免训练中断）
            ref_img = np.random.randint(0, 255, (160, 160), dtype=np.uint8)
        
        # 数据增强（仅训练集）
        if self.is_train:
            # 随机亮度扰动
            ref_img = random_brightness_jitter(
                ref_img,
                brightness_range=(1 - self.brightness_jitter, 1 + self.brightness_jitter),
                random_seed=self.seed + idx
            )
        
        # 生成微小位移目标块+真实位移图
        tgt_img, gt_disp = generate_micro_displacement(
            ref_img,
            min_disp=self.min_disp,
            max_disp=self.max_disp,
            random_seed=self.seed + idx
        )
        
        # 位移图下采样（160×160→40×40，匹配模型输出尺寸）
        gt_disp_down = downsample_disp(gt_disp, scale=4)
        
        # 图片归一化（[0,255]→[-1,1]）
        ref_norm = img_normalize(ref_img, mean=0.5, std=0.5, to_tensor=True)  # [1,160,160]
        tgt_norm = img_normalize(tgt_img, mean=0.5, std=0.5, to_tensor=True)  # [1,160,160]
        
        # 位移图转换为张量（[2,40,40]）
        gt_disp_tensor = torch.from_numpy(gt_disp_down).permute(2, 0, 1).float()  # [2,40,40]
        
        return {
            "ref_patch": ref_norm,
            "tgt_patch": tgt_norm,
            "gt_disp": gt_disp_tensor
        }

# 测试用例
if __name__ == "__main__":
    # 加载配置（需提前准备config.yaml）
    import yaml
    with open("../configs/base_config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # 初始化数据集
    train_dataset = MicroDisplacementDataset(config, is_train=True, data_root="./test_data")
    # 获取单样本
    sample = train_dataset[0]
    print(f"参考块尺寸：{sample['ref_patch'].shape}")
    print(f"目标块尺寸：{sample['tgt_patch'].shape}")
    print(f"真实位移图尺寸：{sample['gt_disp'].shape}")
    print(f"真实位移值：Δx={sample['gt_disp'][0,0,0]:.2f}, Δy={sample['gt_disp'][1,0,0]:.2f}")