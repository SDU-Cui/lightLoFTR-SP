import yaml
import cv2
import numpy as np
from inferencers.inferencer import DisplacementInferencer

# 加载配置
with open("configs/infer_config.yaml", "r") as f:
    config = yaml.safe_load(f)

# 初始化推理器
inferencer = DisplacementInferencer(
    model_path="trained_model.pth",
    config=config
)

# 加载图片（5120×5120）
ref_img = cv2.imread("ref_img.png", cv2.IMREAD_GRAYSCALE)
tgt_img = cv2.imread("tgt_img.png", cv2.IMREAD_GRAYSCALE)

# 端到端推理（输出位移图+ROI位移）
disp_map, roi_disp = inferencer.infer(
    ref_img=ref_img,
    tgt_img=tgt_img,
    roi_coords=[(2360,1450,3160,1865), (1360,1230,1800,1870)]  # 你的ROI
)

# 保存结果
np.save("displacement_map.npy", disp_map)
inferencer.save_roi_results(roi_disp, "roi_displacement.txt")