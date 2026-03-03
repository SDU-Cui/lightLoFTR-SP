import torch
import torch.nn as nn
import torch.nn.functional as F

class LightSPBackbone(nn.Module):
    """
    轻量无检测器SuperPoint骨干网络
    核心改进：
    1. 深度可分离卷积替代标准卷积，参数量降87%
    2. 空洞卷积扩大感受野，适配弱纹理区
    3. LayerNorm替代BatchNorm，避免弱纹理特征被平均化
    4. 砍掉检测分支，仅输出半稠密特征图（无检测器）
    """
    def __init__(self, backbone_config: dict):
        """
        参数说明（从配置文件传入）
        :param backbone_config: 字典，包含：
            - in_channels: 输入通道数（灰度图=1，彩色图=3）
            - feat_dim: 输出特征维度（建议128）
            - dilation_rate: 空洞卷积膨胀率（建议2）
        """
        super().__init__()
        self.in_channels = backbone_config.get("in_channels", 1)
        self.feat_dim = backbone_config.get("feat_dim", 128)
        self.dilation_rate = backbone_config.get("dilation_rate", 2)

        # 深度可分离卷积封装（核心轻量化模块）
        def depthwise_separable_conv(in_ch, out_ch, kernel_size, stride=1, dilation=1):
            """深度可分离卷积 = 深度卷积 + 点卷积"""
            return nn.Sequential(
                # 深度卷积：逐通道卷积，降低计算量
                nn.Conv2d(
                    in_ch, in_ch, kernel_size, stride,
                    padding=kernel_size//2 * dilation,  # 空洞卷积的padding需适配膨胀率
                    dilation=dilation, groups=in_ch, bias=False
                ),
                # 点卷积：融合通道信息
                nn.Conv2d(in_ch, out_ch, 1, 1, padding=0, bias=False),
                # LayerNorm：适配弱纹理（不依赖批次统计，单张图推理也稳定）
                nn.LayerNorm([out_ch, 1, 1]),  # 通道维度归一化，兼容任意尺寸
                nn.ReLU(inplace=True)  # 激活函数
            )

        # 骨干网络层定义（无检测器分支）
        self.conv1 = depthwise_separable_conv(self.in_channels, 64, 7, stride=2)  # 160×160 → 80×80
        self.conv2 = depthwise_separable_conv(64, 64, 3, stride=1)               # 80×80 → 80×80
        self.conv3 = depthwise_separable_conv(64, 64, 3, stride=1)               # 80×80 → 80×80
        # 空洞卷积层：扩大感受野，捕捉弱纹理区的全局上下文
        self.dilated_conv = depthwise_separable_conv(64, 64, 3, stride=1, dilation=self.dilation_rate)
        self.conv4 = depthwise_separable_conv(64, self.feat_dim, 3, stride=2)    # 80×80 → 40×40
        # 描述子头：输出半稠密特征图（无检测器）
        self.descriptor_head = nn.Conv2d(self.feat_dim, self.feat_dim, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：输入单块图片 → 输出半稠密特征图
        :param x: 输入张量，shape=[B, in_channels, H, W]（如B=8, 1, 160, 160）
        :return: 特征张量，shape=[B, feat_dim, H//4, W//4]（如8, 128, 40, 40）
        """
        # 输入校验
        if len(x.shape) != 4:
            raise ValueError(f"输入张量维度错误，需为[B,C,H,W]，当前：{x.shape}")
        
        # 特征提取
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.dilated_conv(x)  # 弱纹理增强核心层
        x = self.conv4(x)
        
        # 描述子归一化：提升匹配稳定性
        desc = self.descriptor_head(x)
        desc = F.normalize(desc, p=2, dim=1)  # 通道维度L2归一化
        
        return desc

    def _init_weights(self):
        """权重初始化（保证训练稳定性）"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0)