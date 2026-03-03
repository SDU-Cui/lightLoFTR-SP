import os
import sys
import yaml
import argparse
import cv2
import numpy as np
import torch
from typing import List, Tuple

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models import LightLoFTRSP
from utils import (
    init_logger, img_normalize, img_patchify, img_unpatchify,
    subpixel_interpolate, monitor_gpu_memory, clear_gpu_cache
)

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="LightLoFTR-SP 大图推理主入口")
    parser.add_argument("--config", type=str, default="configs/infer_config.yaml",
                        help="推理配置文件路径")
    parser.add_argument("--model_path", type=str, required=True,
                        help="训练好的模型权重路径（如：checkpoints/best_model.pth）")
    parser.add_argument("--ref_img", type=str, required=True,
                        help="参考图路径（5120×5120灰度图）")
    parser.add_argument("--tgt_img", type=str, required=True,
                        help="目标图路径（5120×5120灰度图）")
    parser.add_argument("--roi", type=str, default="2360,1450,3160,1865;1360,1230,1800,1870",
                        help="ROI坐标（格式：x1,y1,x2,y2;x1,y1,x2,y2）")
    parser.add_argument("--save_dir", type=str, default="./infer_results",
                        help="推理结果保存目录")
    parser.add_argument("--visualize", action="store_true", default=True,
                        help="是否可视化位移图和ROI结果")
    return parser.parse_args()

def parse_roi(roi_str: str) -> List[Tuple[int, int, int, int]]:
    """解析ROI坐标字符串为列表"""
    roi_list = []
    for roi in roi_str.split(";"):
        if not roi:
            continue
        coords = list(map(int, roi.split(",")))
        if len(coords) != 4:
            raise ValueError(f"ROI坐标格式错误：{roi}（需为x1,y1,x2,y2）")
        roi_list.append((coords[0], coords[1], coords[2], coords[3]))
    return roi_list

def compute_roi_displacement(disp_map: np.ndarray, roi: Tuple[int, int, int, int]) -> dict:
    """计算ROI区域的位移统计（均值、标准差、最大值、最小值）"""
    x1, y1, x2, y2 = roi
    # 裁剪ROI区域
    roi_disp = disp_map[y1:y2, x1:x2]
    # 计算统计值
    dx_mean = np.mean(roi_disp[..., 0])
    dx_std = np.std(roi_disp[..., 0])
    dx_max = np.max(roi_disp[..., 0])
    dx_min = np.min(roi_disp[..., 0])
    
    dy_mean = np.mean(roi_disp[..., 1])
    dy_std = np.std(roi_disp[..., 1])
    dy_max = np.max(roi_disp[..., 1])
    dy_min = np.min(roi_disp[..., 1])
    
    return {
        "roi": (x1, y1, x2, y2),
        "dx": {"mean": dx_mean, "std": dx_std, "max": dx_max, "min": dx_min},
        "dy": {"mean": dy_mean, "std": dy_std, "max": dy_max, "min": dy_min},
        "total_mean": np.mean(np.sqrt(roi_disp[...,0]**2 + roi_disp[...,1]**2))  # 合位移均值
    }

def visualize_results(ref_img: np.ndarray, disp_map: np.ndarray, roi_results: list, save_path: str):
    """可视化位移图和ROI结果"""
    # 1. 位移图可视化（归一化到[0,255]）
    disp_x = disp_map[..., 0]
    disp_y = disp_map[..., 1]
    # 归一化Δx/Δy到[0,255]
    disp_x_norm = ((disp_x - disp_x.min()) / (disp_x.max() - disp_x.min() + 1e-8)) * 255
    disp_y_norm = ((disp_y - disp_y.min()) / (disp_y.max() - disp_y.min() + 1e-8)) * 255
    # 合并为彩色图（Δx=红，Δy=绿）
    vis_img = np.zeros((disp_map.shape[0], disp_map.shape[1], 3), dtype=np.uint8)
    vis_img[..., 0] = disp_x_norm.astype(np.uint8)
    vis_img[..., 1] = disp_y_norm.astype(np.uint8)
    
    # 2. 叠加参考图（透明度0.5）
    ref_img_color = cv2.cvtColor(ref_img, cv2.COLOR_GRAY2BGR)
    vis_img = cv2.addWeighted(vis_img, 0.7, ref_img_color, 0.3, 0)
    
    # 3. 绘制ROI和统计信息
    for idx, roi_res in enumerate(roi_results):
        x1, y1, x2, y2 = roi_res["roi"]
        # 绘制ROI矩形
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # 绘制统计文本
        text = (
            f"ROI{idx+1}: dx={roi_res['dx']['mean']:.2f}, dy={roi_res['dy']['mean']:.2f}, total={roi_res['total_mean']:.2f}"
        )
        cv2.putText(vis_img, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # 4. 保存可视化图
    cv2.imwrite(save_path, vis_img)

def main():
    # 1. 解析命令行参数
    args = parse_args()
    
    # 2. 加载配置文件
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"配置文件不存在：{args.config}")
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    # 3. 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 4. 初始化日志
    logger = init_logger("LightLoFTR-SP-Infer", log_dir="./logs/infer")
    logger.info("="*50 + " 开始推理 LightLoFTR-SP " + "="*50)
    logger.info(f"模型路径：{args.model_path}")
    logger.info(f"参考图：{args.ref_img} | 目标图：{args.tgt_img}")
    logger.info(f"ROI坐标：{args.roi}")
    logger.info(f"结果保存目录：{args.save_dir}")
    
    # 5. 显存监控
    if torch.cuda.is_available():
        monitor_gpu_memory()
    
    # 6. 加载图片（5120×5120灰度图）
    logger.info("加载参考图和目标图...")
    ref_img = cv2.imread(args.ref_img, cv2.IMREAD_GRAYSCALE)
    tgt_img = cv2.imread(args.tgt_img, cv2.IMREAD_GRAYSCALE)
    if ref_img is None or tgt_img is None:
        raise FileNotFoundError("参考图/目标图加载失败！")
    if ref_img.shape != (5120, 5120) or tgt_img.shape != (5120, 5120):
        logger.warning(f"图片尺寸非5120×5120，自动缩放！当前参考图：{ref_img.shape}，目标图：{tgt_img.shape}")
        ref_img = cv2.resize(ref_img, (5120, 5120), interpolation=cv2.INTER_LINEAR)
        tgt_img = cv2.resize(tgt_img, (5120, 5120), interpolation=cv2.INTER_LINEAR)
    
    # 7. 初始化模型
    logger.info("加载LightLoFTR-SP模型...")
    model = LightLoFTRSP(config)
    model.load_pretrained(args.model_path)
    model.eval()  # 推理模式
    
    # 8. 大图分块（640×640块，重叠64px，下采样到160×160）
    logger.info("开始分块处理大图...")
    patch_size = config["patch"]["patch_size"]
    overlap = config["patch"]["overlap"]
    ref_patches, coords = img_patchify(
        ref_img,
        patch_size=patch_size,
        overlap=overlap,
        downsample_scale=4  # 640→160
    )
    tgt_patches, _ = img_patchify(
        tgt_img,
        patch_size=patch_size,
        overlap=overlap,
        downsample_scale=4
    )
    logger.info(f"分块数量：{len(ref_patches)}")
    
    # 9. 逐块推理
    logger.info("开始逐块推理...")
    disp_patches = []
    device = torch.device(config["base"]["device"])
    with torch.no_grad():
        for idx, (ref_patch, tgt_patch) in enumerate(zip(ref_patches, tgt_patches)):
            if idx % 10 == 0:
                logger.info(f"推理进度：{idx+1}/{len(ref_patches)}")
            
            # 归一化+转换为张量
            ref_tensor = img_normalize(ref_patch, to_tensor=True).unsqueeze(0).to(device)  # [1,1,160,160]
            tgt_tensor = img_normalize(tgt_patch, to_tensor=True).unsqueeze(0).to(device)
            
            # 模型推理（输出[1,2,40,40]）
            disp_tensor = model.infer_single_pair(ref_tensor, tgt_tensor)
            
            # 转换为numpy（40×40×2）
            disp_np = disp_tensor.squeeze(0).permute(1,2,0).cpu().numpy()
            
            # 亚像素后处理
            disp_sub = subpixel_interpolate(disp_np, device=device)
            disp_patches.append(disp_sub)
    
    # 10. 位移图拼接（40×40块→5120×5120全图）
    logger.info("拼接位移图...")
    disp_map = img_unpatchify(
        disp_patches,
        coords,
        img_size=(5120, 5120),
        patch_size=patch_size,
        overlap=overlap,
        upsample_scale=16  # 40×40→640×640
    )
    
    # 11. 计算ROI位移统计
    logger.info("计算ROI位移统计...")
    roi_list = parse_roi(args.roi)
    roi_results = []
    for roi in roi_list:
        roi_res = compute_roi_displacement(disp_map, roi)
        roi_results.append(roi_res)
        logger.info(
            f"ROI {roi} 统计：\n"
            f"  Δx：均值={roi_res['dx']['mean']:.4f}, 标准差={roi_res['dx']['std']:.4f}, 最大={roi_res['dx']['max']:.4f}, 最小={roi_res['dx']['min']:.4f}\n"
            f"  Δy：均值={roi_res['dy']['mean']:.4f}, 标准差={roi_res['dy']['std']:.4f}, 最大={roi_res['dy']['max']:.4f}, 最小={roi_res['dy']['min']:.4f}\n"
            f"  合位移均值：{roi_res['total_mean']:.4f}像素"
        )
    
    # 12. 保存结果
    logger.info("保存推理结果...")
    # 保存位移图（numpy格式）
    disp_npy_path = os.path.join(args.save_dir, "displacement_map.npy")
    np.save(disp_npy_path, disp_map)
    # 保存ROI统计结果（txt）
    roi_txt_path = os.path.join(args.save_dir, "roi_displacement.txt")
    with open(roi_txt_path, "w", encoding="utf-8") as f:
        for idx, roi_res in enumerate(roi_results):
            f.write(f"=== ROI{idx+1} ===\n")
            f.write(f"坐标：{roi_res['roi']}\n")
            f.write(f"Δx - 均值：{roi_res['dx']['mean']:.4f}, 标准差：{roi_res['dx']['std']:.4f}, 最大：{roi_res['dx']['max']:.4f}, 最小：{roi_res['dx']['min']:.4f}\n")
            f.write(f"Δy - 均值：{roi_res['dy']['mean']:.4f}, 标准差：{roi_res['dy']['std']:.4f}, 最大：{roi_res['dy']['max']:.4f}, 最小：{roi_res['dy']['min']:.4f}\n")
            f.write(f"合位移均值：{roi_res['total_mean']:.4f}像素\n\n")
    
    # 13. 可视化结果
    if args.visualize:
        vis_path = os.path.join(args.save_dir, "displacement_visualize.png")
        visualize_results(ref_img, disp_map, roi_results, vis_path)
        logger.info(f"可视化结果已保存至：{vis_path}")
    
    # 14. 清理显存
    if torch.cuda.is_available():
        clear_gpu_cache()
    
    logger.info("="*50 + " 推理完成 " + "="*50)
    logger.info(f"所有结果已保存至：{args.save_dir}")

if __name__ == "__main__":
    main()