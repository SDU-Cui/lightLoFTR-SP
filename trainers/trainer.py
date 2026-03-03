import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from typing import Dict, Optional

from models.whole_model import LightLoFTRSP
from .loss_functions import DisplacementLoss
from utils.logger_utils import init_logger
from utils.memory_utils import monitor_gpu_memory

class DisplacementTrainer:
    """
    LightLoFTR-SP 训练器
    核心功能：
    1. 混合精度训练（FP16），降低显存占用
    2. 显存实时监控，防止OOM
    3. 断点续训，自动保存最佳模型
    4. 训练/验证日志记录，可视化损失曲线
    """
    def __init__(self, model: LightLoFTRSP, config: dict, logger=None):
        """
        :param model: LightLoFTR-SP模型实例
        :param config: 全局配置字典
        :param logger: 日志实例（None则自动初始化）
        """
        # 基础配置
        self.config = config
        self.device = torch.device(config["base"]["device"])
        self.dtype = torch.float16 if config["base"]["dtype"] == "float16" else torch.float32
        self.epochs = config["train"]["max_epoch"]
        self.save_interval = config["train"]["save_interval"]  # 每N epoch保存一次
        self.ckpt_dir = config["train"]["ckpt_dir"]  # 权重保存目录
        self.best_loss = float("inf")  # 最佳验证损失
        
        # 模型
        self.model = model
        self.model.train()
        
        # 损失函数
        self.loss_fn = DisplacementLoss(config["loss"]).to(self.device)
        
        # 优化器
        self.optimizer = self._init_optimizer()
        
        # 学习率调度器
        self.scheduler = self._init_scheduler()
        
        # 混合精度训练（FP16）
        self.scaler = GradScaler() if self.dtype == torch.float16 else None
        
        # 日志
        self.logger = logger if logger is not None else init_logger("trainer_logs")
        
        # 初始化保存目录
        os.makedirs(self.ckpt_dir, exist_ok=True)
        
        # 显存监控
        self.memory_monitor = monitor_gpu_memory if self.device.type == "cuda" else None

    def _init_optimizer(self) -> optim.Optimizer:
        """初始化优化器（AdamW，适配轻量化模型）"""
        optim_config = self.config["train"]["optimizer"]
        if optim_config["type"] == "adamw":
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=float(optim_config["lr"]),
                weight_decay=float(optim_config["weight_decay"]),
                betas=(optim_config["beta1"], optim_config["beta2"])
            )
        elif optim_config["type"] == "sgd":
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=float(optim_config["lr"]),
                momentum=float(optim_config["momentum"]),
                weight_decay=float(optim_config["weight_decay"])
            )
        else:
            raise ValueError(f"不支持的优化器类型：{optim_config['type']}")
        return optimizer

    def _init_scheduler(self) -> Optional[optim.lr_scheduler.LRScheduler]:
        """初始化学习率调度器（余弦退火）"""
        scheduler_config = self.config["train"]["scheduler"]
        if scheduler_config["type"] == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.epochs,
                eta_min=scheduler_config["min_lr"]
            )
        elif scheduler_config["type"] == "step":
            scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_config["step_size"],
                gamma=scheduler_config["gamma"]
            )
        elif scheduler_config["type"] == "none":
            scheduler = None
        else:
            raise ValueError(f"不支持的调度器类型：{scheduler_config['type']}")
        return scheduler

    def _train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        单步训练（前向+反向+优化）
        :param batch: 数据批次，包含：
            - ref_patch: 参考图块 [B,1,160,160]
            - tgt_patch: 目标图块 [B,1,160,160]
            - gt_disp: 真实位移图 [B,2,40,40]
        :return: 损失字典
        """
        # 1. 数据移至设备
        ref_patch = batch["ref_patch"].to(self.device)
        tgt_patch = batch["tgt_patch"].to(self.device)
        gt_disp = batch["gt_disp"].to(self.device)
        
        # 2. 梯度清零
        self.optimizer.zero_grad()
        
        # 3. 混合精度前向传播
        if self.scaler is not None:
            with autocast():
                pred_disp = self.model(ref_patch, tgt_patch)
                loss_dict = self.loss_fn(pred_disp, gt_disp, ref_patch)
                total_loss = loss_dict["total_loss"]
        else:
            pred_disp = self.model(ref_patch, tgt_patch)
            loss_dict = self.loss_fn(pred_disp, gt_disp, ref_patch)
            total_loss = loss_dict["total_loss"]
        
        # 4. 反向传播
        if self.scaler is not None:
            self.scaler.scale(total_loss).backward()
            # 梯度裁剪（防止梯度爆炸）
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
        
        return loss_dict

    @torch.no_grad()
    def _val_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        单步验证（无梯度）
        :param batch: 数据批次（同train_step）
        :return: 损失字典
        """
        self.model.eval()
        # 数据移至设备
        ref_patch = batch["ref_patch"].to(self.device)
        tgt_patch = batch["tgt_patch"].to(self.device)
        gt_disp = batch["gt_disp"].to(self.device)
        
        # 前向传播
        if self.scaler is not None:
            with torch.amp.autocast():
                pred_disp = self.model(ref_patch, tgt_patch)
                loss_dict = self.loss_fn(pred_disp, gt_disp, ref_patch)
        else:
            pred_disp = self.model(ref_patch, tgt_patch)
            loss_dict = self.loss_fn(pred_disp, gt_disp, ref_patch)
        
        self.model.train()
        return loss_dict

    def train_epoch(self, train_loader: DataLoader, epoch: int) -> float:
        """
        单epoch训练
        :param train_loader: 训练数据加载器
        :param epoch: 当前epoch
        :return: 平均训练损失
        """
        total_loss = 0.0
        total_reg_loss = 0.0
        total_weak_loss = 0.0
        total_smooth_loss = 0.0
        batch_num = len(train_loader)
        
        # 显存监控
        if self.memory_monitor is not None:
            self.memory_monitor()
        
        start_time = time.time()
        for batch_idx, batch in enumerate(train_loader):
            # 单步训练
            loss_dict = self._train_step(batch)
            
            # 累加损失
            total_loss += loss_dict["total_loss"].item()
            total_reg_loss += loss_dict["reg_loss"].item()
            total_weak_loss += loss_dict["weak_loss"].item()
            total_smooth_loss += loss_dict["smooth_loss"].item()
            
            # 打印批次日志
            if (batch_idx + 1) % 10 == 0:
                self.logger.info(
                    f"Epoch [{epoch+1}/{self.epochs}] | Batch [{batch_idx+1}/{batch_num}] | "
                    f"Total Loss: {loss_dict['total_loss'].item():.6f} | "
                    f"Reg Loss: {loss_dict['reg_loss'].item():.6f} | "
                    f"Weak Loss: {loss_dict['weak_loss'].item():.6f} | "
                    f"Smooth Loss: {loss_dict['smooth_loss'].item():.6f}"
                )
        
        # 平均损失
        avg_loss = total_loss / batch_num
        avg_reg_loss = total_reg_loss / batch_num
        avg_weak_loss = total_weak_loss / batch_num
        avg_smooth_loss = total_smooth_loss / batch_num
        
        # epoch日志
        self.logger.info(
            f"===== Epoch [{epoch+1}/{self.epochs}] Train Summary ====="
            f"\nAvg Total Loss: {avg_loss:.6f} | Avg Reg Loss: {avg_reg_loss:.6f} | "
            f"Avg Weak Loss: {avg_weak_loss:.6f} | Avg Smooth Loss: {avg_smooth_loss:.6f} | "
            f"Time: {time.time() - start_time:.2f}s"
        )
        
        # 学习率调度
        if self.scheduler is not None:
            self.scheduler.step()
            self.logger.info(f"Current LR: {self.optimizer.param_groups[0]['lr']:.8f}")
        
        return avg_loss

    def val_epoch(self, val_loader: DataLoader, epoch: int) -> float:
        """
        单epoch验证
        :param val_loader: 验证数据加载器
        :param epoch: 当前epoch
        :return: 平均验证损失
        """
        total_loss = 0.0
        batch_num = len(val_loader)
        
        start_time = time.time()
        for batch_idx, batch in enumerate(val_loader):
            loss_dict = self._val_step(batch)
            total_loss += loss_dict["total_loss"].item()
        
        # 平均损失
        avg_loss = total_loss / batch_num
        
        # 验证日志
        self.logger.info(
            f"===== Epoch [{epoch+1}/{self.epochs}] Val Summary ====="
            f"\nAvg Total Loss: {avg_loss:.6f} | Time: {time.time() - start_time:.2f}s"
        )
        
        # 保存最佳模型
        if avg_loss < self.best_loss:
            self.best_loss = avg_loss
            ckpt_path = os.path.join(self.ckpt_dir, "best_model.pth")
            self.model.save_checkpoint(ckpt_path, epoch, avg_loss)
            self.logger.info(f"✅ 最佳模型更新！Val Loss: {self.best_loss:.6f} | 保存至: {ckpt_path}")
        
        return avg_loss

    def load_checkpoint(self, ckpt_path: str):
        """
        断点续训：加载训练状态
        :param ckpt_path: 断点权重路径
        """
        if not os.path.exists(ckpt_path):
            self.logger.warning(f"断点文件不存在：{ckpt_path}，从头开始训练")
            return
        
        checkpoint = torch.load(ckpt_path, map_location=self.device)
        # 加载模型权重
        self.model.load_state_dict(checkpoint["model_state_dict"])
        # 加载优化器状态
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        # 加载调度器状态
        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        # 加载训练状态
        start_epoch = checkpoint["epoch"] + 1
        self.best_loss = checkpoint.get("best_loss", float("inf"))
        
        self.logger.info(f"✅ 断点续训加载完成 | 恢复至Epoch {start_epoch} | 最佳Val Loss: {self.best_loss:.6f}")
        return start_epoch

    def save_checkpoint(self, epoch: int, train_loss: float, val_loss: float):
        """
        保存训练断点（包含模型、优化器、调度器状态）
        :param epoch: 当前epoch
        :param train_loss: 训练损失
        :param val_loss: 验证损失
        """
        ckpt_path = os.path.join(self.ckpt_dir, f"epoch_{epoch+1}.pth")
        checkpoint = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_loss": self.best_loss,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "config": self.config
        }
        torch.save(checkpoint, ckpt_path)
        self.logger.info(f"✅ 断点保存完成 | Epoch {epoch+1} | 保存至: {ckpt_path}")

    def train(self, train_loader: DataLoader, val_loader: DataLoader, resume_ckpt: str = None):
        """
        完整训练流程
        :param train_loader: 训练数据加载器
        :param val_loader: 验证数据加载器
        :param resume_ckpt: 断点续训路径（None则从头训练）
        """
        # 断点续训
        start_epoch = 0
        if resume_ckpt is not None:
            start_epoch = self.load_checkpoint(resume_ckpt)
        
        # 训练主循环
        self.logger.info(f"🚀 开始训练 | 总Epochs: {self.epochs} | 起始Epoch: {start_epoch+1}")
        for epoch in range(start_epoch, self.epochs):
            # 训练epoch
            train_loss = self.train_epoch(train_loader, epoch)
            
            # 验证epoch（每1个epoch验证一次）
            val_loss = self.val_epoch(val_loader, epoch)
            
            # 定期保存断点
            if (epoch + 1) % self.save_interval == 0:
                self.save_checkpoint(epoch, train_loss, val_loss)
        
        # 训练完成
        self.logger.info(f"🎉 训练完成！最佳Val Loss: {self.best_loss:.6f}")
        # 保存最终模型
        final_ckpt = os.path.join(self.ckpt_dir, "final_model.pth")
        self.model.save_checkpoint(final_ckpt, self.epochs-1, val_loss)
        self.logger.info(f"✅ 最终模型保存至: {final_ckpt}")