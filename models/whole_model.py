import torch
import torch.nn as nn
from .backbone import LightSPBackbone
from .matcher_head import LocalDisplacementHead
from .post_process import SubpixelPostProcess

class LightLoFTRSP(nn.Module):
    """
    LightLoFTR-SP完整模型
    端到端流程：输入成对图片块 → 输出亚像素位移图
    """
    def __init__(self, config: dict):
        """
        :param config: 全局配置字典（从yaml文件加载）
        """
        super().__init__()
        self.config = config
        self.device = torch.device(config["base"]["device"])
        self.dtype = torch.float16 if config["base"]["dtype"] == "float16" else torch.float32

        # 初始化子模块
        self.backbone = LightSPBackbone(config["model"]["backbone"]).to(self.device, dtype=self.dtype)
        self.matcher = LocalDisplacementHead(
            feat_dim=config["model"]["backbone"]["feat_dim"],
            window_size=config["model"]["matcher"]["window_size"]
        ).to(self.device, dtype=self.dtype)
        self.post_process = SubpixelPostProcess(config["model"]["post_process"]).to(self.device, dtype=self.dtype)

        # 尺度映射系数：特征像素 → 原图像素（16倍：160×160块→40×40特征图）
        self.scale_factor = config["patch"]["patch_size"] // config["model"]["backbone"].get("feat_size", 40)  # 640//40=16

        # 权重初始化
        self.backbone._init_weights()
        self.matcher._init_weights()

    def forward(self, ref_patch: torch.Tensor, tgt_patch: torch.Tensor) -> torch.Tensor:
        """
        前向传播：输入成对图片块 → 输出亚像素位移图（原图像素单位）
        :param ref_patch: 参考图块，shape=[B, 1, 160, 160]
        :param tgt_patch: 目标图块，shape=[B, 1, 160, 160]
        :return: 位移张量，shape=[B, 2, 40, 40]（Δx, Δy，原图像素单位）
        """
        # 类型转换（FP16降显存）
        ref_patch = ref_patch.to(self.device, dtype=self.dtype)
        tgt_patch = tgt_patch.to(self.device, dtype=self.dtype)

        # 1. 特征提取（无检测器，半稠密特征）
        ref_feat = self.backbone(ref_patch)
        tgt_feat = self.backbone(tgt_patch)

        # 2. 局部微小位移回归（特征像素单位）
        disp_feat = self.matcher(ref_feat, tgt_feat)

        # 3. 尺度映射：特征像素 → 原图像素
        disp_patch = disp_feat * self.scale_factor

        # 4. 亚像素后处理（细化+去噪）
        disp_subpixel = self.post_process(disp_patch)

        return disp_subpixel

    @torch.no_grad()
    def infer_single_pair(self, ref_patch: torch.Tensor, tgt_patch: torch.Tensor) -> torch.Tensor:
        """
        推理模式（无梯度，提升速度）
        :param ref_patch: 参考图块，shape=[1, 1, 160, 160]
        :param tgt_patch: 目标图块，shape=[1, 1, 160, 160]
        :return: 位移张量，shape=[1, 2, 40, 40]（原图像素单位）
        """
        self.eval()
        return self.forward(ref_patch, tgt_patch)

    def load_pretrained(self, ckpt_path: str):
        """加载预训练权重"""
        checkpoint = torch.load(ckpt_path, map_location=self.device)
        self.load_state_dict(checkpoint["model_state_dict"])
        print(f"✅ 预训练权重加载完成：{ckpt_path}")

    def save_checkpoint(self, ckpt_path: str, epoch: int, loss: float):
        """保存模型权重"""
        checkpoint = {
            "epoch": epoch,
            "loss": loss,
            "model_state_dict": self.state_dict(),
            "config": self.config
        }
        torch.save(checkpoint, ckpt_path)
        print(f"✅ 模型权重保存完成：{ckpt_path}")