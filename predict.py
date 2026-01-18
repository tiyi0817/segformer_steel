import os
import cv2
import numpy as np
from mmseg.apis import init_segmentor, inference_segmentor
import torch.nn as nn

def convert_syncbn_to_bn(module):
    """
    Recursively convert all SyncBatchNorm layers to BatchNorm2d
    """
    module_output = module
    if isinstance(module, nn.SyncBatchNorm):
        module_output = nn.BatchNorm2d(
            module.num_features,
            eps=module.eps,
            momentum=module.momentum,
            affine=module.affine,
            track_running_stats=module.track_running_stats
        )
        if module.affine:
            module_output.weight.data = module.weight.data.clone()
            module_output.bias.data = module.bias.data.clone()
        module_output.running_mean = module.running_mean.clone()
        module_output.running_var = module.running_var.clone()

    for name, child in module.named_children():
        module_output.add_module(name, convert_syncbn_to_bn(child))

    return module_output


# ================== 路径配置 ==================
config_file = "D:\PycharmProjects\segformer\model/run1\segformer.b5.640x640.ade.160k.py"
checkpoint_file = "D:\PycharmProjects\segformer\model/run1\iter_8000.pth"

img_dir = "F:\steel-de\seg\seg_img/test/train_data_50\JPEGImages"
out_dir = "F:\steel-de\seg\seg_img/test\infer_results/segformer_test50"
mask_dir = os.path.join(out_dir, "masks")
overlay_dir = os.path.join(out_dir, "overlays")

os.makedirs(mask_dir, exist_ok=True)
os.makedirs(overlay_dir, exist_ok=True)

# ================== 初始化模型 ==================
model = init_segmentor(
    config_file,
    checkpoint_file,
    device='cpu'   # 没GPU就用 'cpu'
)

# 2. 转换 SyncBN → BN（关键）
model = convert_syncbn_to_bn(model)

# 3. eval 模式
model.eval()

# ================== 类别颜色定义（BGR，OpenCV格式） ==================
# ⚠️ 建议：背景 cls0 不叠加，避免整图染色
CLASS_COLORS = {
    1: (0, 0, 255), # cls0 - 红色
    2: (0, 255, 0), # cls1 - 绿色
    3: (255, 0, 0), # cls2 - 蓝色
    4: (0, 255, 255), # cls3 - 黄色
}

# ================== 批量推理 ==================
for img_name in sorted(os.listdir(img_dir)):
    if not img_name.lower().endswith(('.jpg', '.png', '.bmp')):
        continue

    img_path = os.path.join(img_dir, img_name)

    # ---------- 推理 ----------
    result = inference_segmentor(model, img_path)

    # mmseg 0.11.x 返回 list
    pred = result[0]                 # (H, W), int64
    pred = np.squeeze(pred).astype(np.uint8)

    # ---------- 调试：确认是否预测出缺陷 ----------
    # print(img_name, np.unique(pred))

    name, _ = os.path.splitext(img_name)

    # ================== 1️⃣ 保存原始 mask（类别ID） ==================
    mask_path = os.path.join(mask_dir, name + ".png")
    cv2.imwrite(mask_path, pred)

#     # ================== 2️⃣ 保存纯彩色 mask ==================
#     h, w = pred.shape
#     color_mask = np.zeros((h, w, 3), dtype=np.uint8)

#     for cls_id, color in CLASS_COLORS.items():
#         color_mask[pred == cls_id] = color

#     color_path = os.path.join(out_dir, name + "_color.png")
#     cv2.imwrite(color_path, color_mask)

    # ================== 3️⃣ 保存 overlay（叠加原图） ==================
    img = cv2.imread(img_path)
    if img is None:
        print(f"❌ 无法读取图像: {img_path}")
        continue

    overlay = img.copy()
    alpha = 0.4   # 掩膜透明度（0.3~0.5 推荐）

    for cls_id, color in CLASS_COLORS.items():
        mask = (pred == cls_id)
        overlay[mask] = (
            overlay[mask] * (1 - alpha) + np.array(color) * alpha
        ).astype(np.uint8)

    overlay_path = os.path.join(overlay_dir, name + ".png")
    cv2.imwrite(overlay_path, overlay)

print("✅ 推理与可视化全部完成")

