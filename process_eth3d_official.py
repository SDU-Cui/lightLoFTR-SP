import os
import sys
import cv2
import numpy as np

# ===================== 精准匹配你的文件结构 ======================
ETH3D_ROOT = r"C:\Users\crp\project\lightLoFTR-SP\data\eth3d_raw"
OUTPUT_ROOT = r"C:\Users\crp\project\lightLoFTR-SP\data\eth3d_processed"
# 你的场景真实名称（来自tree命令）
SCENES = ["tunnel", "storage_room", "storage_room_2", "office", "terrace"]
# 支持的图片格式
IMG_FORMATS = [".png", ".jpg", ".jpeg"]
# =================================================================

def weak_texture_augment(img):
    """弱纹理增强（适配建筑场景）"""
    # 降低对比度（模拟弱纹理）
    img = cv2.convertScaleAbs(img, alpha=0.7, beta=0)
    # 轻微高斯模糊
    img = cv2.GaussianBlur(img, (3, 3), 0.5)
    return img

def get_all_img_paths(scene_path):
    """递归遍历所有子目录，找到所有图片"""
    img_paths = []
    # 递归遍历scene_path下的所有文件
    for root, _, files in os.walk(scene_path):
        for file in files:
            if any(file.lower().endswith(fmt) for fmt in IMG_FORMATS):
                img_paths.append(os.path.join(root, file))
    return img_paths

def process_single_img(img_path, output_dir, img_name_prefix):
    """处理单张图片：缩放→分块→保存"""
    # 1. 读取图片（直接读灰度图）
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"⚠️ 读取失败：{img_path}")
        return
    
    # 2. 缩放至5120×5120（适配分块逻辑）
    img_scaled = cv2.resize(img, (5120, 5120), interpolation=cv2.INTER_LINEAR)
    h, w = img_scaled.shape
    print(f"  原始尺寸：{img.shape} → 缩放后：{h}×{w}")
    
    # 3. 切分640×640块（含重叠）→ 下采样到160×160
    patch_size = 640
    overlap = 64
    step = patch_size - overlap
    patch_idx = 0
    
    # 只取前2行×前2列（生成4个块，快速验证）
    for y in range(0, h - patch_size + 1, step):
        for x in range(0, w - patch_size + 1, step):
            # 切分块
            patch = img_scaled[y:y+patch_size, x:x+patch_size]
            # 下采样到160×160
            patch_down = cv2.resize(patch, (160, 160), interpolation=cv2.INTER_LINEAR)
            # 弱纹理增强
            patch_weak = weak_texture_augment(patch_down)
            # 保存块
            save_name = f"{img_name_prefix}_patch{patch_idx}.png"
            save_path = os.path.join(output_dir, save_name)
            cv2.imwrite(save_path, patch_weak)
            if os.path.exists(save_path):
                print(f"    ✅ 保存成功：{save_name}")
            patch_idx += 1

def process_eth3d_match():
    """完全匹配你的文件结构的预处理脚本"""
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    print(f"📌 输出目录：{OUTPUT_ROOT}")
    print("🔍 开始递归查找所有图片（适配多层嵌套目录）\n")

    # 遍历每个场景
    for scene in SCENES:
        scene_path = os.path.join(ETH3D_ROOT, scene)
        if not os.path.exists(scene_path):
            print(f"❌ 场景{scene}不存在：{scene_path}")
            continue
        
        # 递归找所有图片
        img_paths = get_all_img_paths(scene_path)
        if not img_paths:
            print(f"❌ 场景{scene}未找到任何图片")
            continue
        
        print(f"✅ 场景{scene}找到 {len(img_paths)} 张图片")
        # 创建场景输出目录
        scene_output = os.path.join(OUTPUT_ROOT, scene)
        os.makedirs(scene_output, exist_ok=True)
        
        # 处理前3张图片（快速验证，足够生成训练样本）
        for idx, img_path in enumerate(img_paths):
            img_name = os.path.basename(img_path).split(".")[0]  # 去掉后缀
            print(f"\n  处理第{idx+1}张：{os.path.basename(img_path)}")
            process_single_img(img_path, scene_output, img_name)

    print(f"\n🎉 预处理完成！所有图片已保存至：{OUTPUT_ROOT}")
    print(f"🔍 验证路径：{OUTPUT_ROOT}\\tunnel （应有patch图片）")

if __name__ == "__main__":
    process_eth3d_match()