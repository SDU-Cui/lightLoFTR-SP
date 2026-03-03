import os
import sys
import yaml
import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader

# 添加项目根目录到Python路径（解决模块导入问题）
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data import MicroDisplacementDataset
from models import LightLoFTRSP
from trainers import DisplacementTrainer
from utils import init_logger, monitor_gpu_memory, clear_gpu_cache

def set_random_seed(seed: int = 42):
    """设置随机种子，保证训练可复现"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="LightLoFTR-SP 训练主入口")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml",
                        help="训练配置文件路径（默认：configs/train_config.yaml）")
    parser.add_argument("--resume", type=str, default=None,
                        help="断点续训权重路径（如：checkpoints/epoch_50.pth）")
    parser.add_argument("--data_root", type=str, default="./data/eth3d_train",
                        help="真实大图数据根目录")
    parser.add_argument("--synthetic_root", type=str, default="./data/synthetic_weak_texture",
                        help="合成弱纹理样本根目录")
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints",
                        help="模型权重保存目录")
    return parser.parse_args()

def main():
    # 1. 解析命令行参数
    args = parse_args()
    
    # 2. 加载配置文件
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"配置文件不存在：{args.config}")
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    # 3. 更新配置（命令行参数覆盖配置文件）
    config["train"]["ckpt_dir"] = args.ckpt_dir
    config["base"]["seed"] = config["base"].get("seed", 42)
    
    # 4. 设置随机种子
    set_random_seed(config["base"]["seed"])
    
    # 5. 初始化日志
    logger = init_logger("LightLoFTR-SP-Train", log_dir="./logs/train")
    logger.info("="*50 + " 开始训练 LightLoFTR-SP " + "="*50)
    logger.info(f"配置文件：{args.config}")
    logger.info(f"断点续训：{args.resume if args.resume else '否'}")
    logger.info(f"数据根目录：{args.data_root}")
    
    # 6. 显存监控（CUDA）
    if torch.cuda.is_available():
        monitor_gpu_memory()
    else:
        logger.warning("未检测到CUDA，使用CPU训练（速度极慢，建议使用GPU）")
    
    # 7. 初始化数据集
    logger.info("开始加载数据集...")
    # 训练集
    train_dataset = MicroDisplacementDataset(
        config=config,
        is_train=True,
        data_root=args.data_root,
        synthetic_root=args.synthetic_root
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        num_workers=config["train"].get("num_workers", 4),
        pin_memory=True,  # 加速GPU数据加载
        drop_last=True    # 丢弃最后不完整批次
    )
    
    # 验证集（使用训练集的子集，也可单独指定验证集目录）
    val_dataset = MicroDisplacementDataset(
        config=config,
        is_train=False,
        data_root=args.data_root.replace("train", "val"),  # 验证集目录
        synthetic_root=args.synthetic_root
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=config["train"].get("num_workers", 4),
        pin_memory=True
    )
    logger.info(f"训练集样本数：{len(train_dataset)} | 验证集样本数：{len(val_dataset)}")
    
    # 8. 初始化模型
    logger.info("初始化 LightLoFTR-SP 模型...")
    model = LightLoFTRSP(config)
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型总参数量：{total_params/1e6:.2f}M | 可训练参数量：{trainable_params/1e6:.2f}M")
    
    # 9. 初始化训练器
    trainer = DisplacementTrainer(model=model, config=config, logger=logger)
    
    # 10. 启动训练
    logger.info("🚀 启动训练...")
    try:
        trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            resume_ckpt=args.resume
        )
    except KeyboardInterrupt:
        logger.error("训练被手动中断！")
        # 保存中断时的模型
        interrupt_ckpt = os.path.join(args.ckpt_dir, "interrupt_model.pth")
        model.save_checkpoint(interrupt_ckpt, epoch=-1, loss=0.0)
        logger.info(f"中断模型已保存至：{interrupt_ckpt}")
    except Exception as e:
        logger.error(f"训练异常：{str(e)}", exc_info=True)
        raise e
    finally:
        # 清理显存
        if torch.cuda.is_available():
            clear_gpu_cache()
        logger.info("训练流程结束！")

if __name__ == "__main__":
    main()