import numpy as np
from ultralytics import YOLO
import cv2
from mmseg.apis import init_segmentor, inference_segmentor
import torch.nn as nn

class_colors = {
    1: (0, 0, 255), # cls0 - 红色
    2: (0, 255, 0), # cls1 - 绿色
    3: (255, 0, 0), # cls2 - 蓝色
    4: (0, 255, 255), # cls3 - 黄色
}

def yolo_cls_binary_infer(
    model,
    img,
    conf_thres=0.5,
):
    """
    YOLOv8 classification 二分类推理
    返回:
        1 -> 有缺陷
        0 -> 无缺陷
    """

    results = model.predict(
        source=img,
        imgsz=256,
        save=False,
        verbose=False
    )

    r = results[0]

    # 预测类别
    cls_id = int(r.probs.top1)
    conf = float(r.probs.top1conf)

    # 置信度过滤（可选，但强烈建议）
    if conf < conf_thres:
        return 0

    return cls_id


def load_yolo_model(model_path):
    model = YOLO(model_path)
    return model

    # vis_img, infos, masks = yolo_seg_infer_single(
    #     model,
    #     img,
    #     imgsz=256,
    #     conf_thres=0.15,
    #     class_colors=CLASS_COLORS
    # )

def segformer_infer_single(
    model,
    img,
    alpha=0.4
):

    # ========== 推理 ==========
    result = inference_segmentor(model, img)
    pred = result[0]
    pred = np.squeeze(pred).astype(np.uint8)

    # ========== overlay ==========
    overlay = img.copy()

    for cls_id, color in class_colors.items():
        mask = (pred == cls_id)
        overlay[mask] = (
            overlay[mask] * (1 - alpha) + np.array(color) * alpha
        ).astype(np.uint8)

    # ========== 统计 ==========
    stat = {}
    for cls_id in np.unique(pred):
        if cls_id == 0:
            continue
        stat[int(cls_id)] = int((pred == cls_id).sum())

    return pred, overlay, stat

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


def load_segformer_model(model_path, config_file):
    model = init_segmentor(
        config_file,
        model_path,
        device='cpu'  # 没GPU就用 'cpu'
    )

    # 2. 转换 SyncBN → BN（关键）
    model = convert_syncbn_to_bn(model)

    # 3. eval 模式
    model.eval()
    return model

