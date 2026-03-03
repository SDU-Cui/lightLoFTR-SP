import os
import random
import shutil

# ===================== 配置参数 ======================
# 你的ETH3D预处理后目录（生成的patch图片）
ETH3D_PROCESSED = r"C:\Users\crp\project\lightLoFTR-SP\data\eth3d_processed"
# 划分后的训练/验证集目录
TRAIN_ROOT = r"C:\Users\crp\project\lightLoFTR-SP\data\eth3d_train"
VAL_ROOT = r"C:\Users\crp\project\lightLoFTR-SP\data\eth3d_val"
# 验证集比例（20%）
VAL_RATIO = 0.2
# 随机种子（固定，保证划分结果可复现）
SEED = 42
# ====================================================

def split_train_val():
    # 初始化随机种子
    random.seed(SEED)
    # 创建训练/验证集目录
    os.makedirs(TRAIN_ROOT, exist_ok=True)
    os.makedirs(VAL_ROOT, exist_ok=True)
    
    # 遍历每个场景（tunnel/storage_room等）
    for scene in os.listdir(ETH3D_PROCESSED):
        scene_path = os.path.join(ETH3D_PROCESSED, scene)
        if not os.path.isdir(scene_path):
            continue
        
        # 1. 获取该场景下所有patch图片
        patch_paths = [
            os.path.join(scene_path, f) 
            for f in os.listdir(scene_path) 
            if f.endswith(".png")
        ]
        if not patch_paths:
            print(f"⚠️ 场景{scene}无图片，跳过")
            continue
        
        # 2. 随机打乱+划分
        random.shuffle(patch_paths)
        val_num = int(len(patch_paths) * VAL_RATIO)
        val_paths = patch_paths[:val_num]  # 前20%作为验证集
        train_paths = patch_paths[val_num:]  # 后80%作为训练集
        
        # 3. 创建场景的训练/验证目录
        train_scene_dir = os.path.join(TRAIN_ROOT, scene)
        val_scene_dir = os.path.join(VAL_ROOT, scene)
        os.makedirs(train_scene_dir, exist_ok=True)
        os.makedirs(val_scene_dir, exist_ok=True)
        
        # 4. 复制图片到对应目录
        # 训练集
        for path in train_paths:
            shutil.copy(path, os.path.join(train_scene_dir, os.path.basename(path)))
        # 验证集
        for path in val_paths:
            shutil.copy(path, os.path.join(val_scene_dir, os.path.basename(path)))
        
        print(f"✅ 场景{scene}划分完成：")
        print(f"   训练集：{len(train_paths)}张 | 验证集：{len(val_paths)}张")
    
    print(f"\n🎉 整体划分完成！")
    print(f"训练集目录：{TRAIN_ROOT}")
    print(f"验证集目录：{VAL_ROOT}")

if __name__ == "__main__":
    split_train_val()