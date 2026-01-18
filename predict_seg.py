import os
import cv2
import csv
import numpy as np
from ultralytics import YOLO

# ================== 参数区 ==================
MODEL_PATH = r"F:\history_runs\5090\train6\weights\best.pt"
IMG_DIR = r"F:\steel-de\seg\seg_img/test/train_data_50\JPEGImages"

OUT_DIR = r"F:\steel-de\seg\seg_img\test\infer_results\yolo_test50"
VIS_DIR = os.path.join(OUT_DIR, "vis")
MASK_DIR = os.path.join(OUT_DIR, "masks")
CSV_PATH = os.path.join(OUT_DIR, "defect_stat.csv")

IMGSZ = 256
CONF_THRES = 0.15
DEVICE = "cpu"   # "cuda" / "cuda:0"
# ===========================================

# ================== 类别颜色映射（BGR） ==================
# 根据你的 4 类缺陷定义
CLASS_COLORS = {
    1: (0, 0, 255),     # cls0 - 红色
    2: (0, 255, 0),     # cls1 - 绿色
    3: (255, 0, 0),     # cls2 - 蓝色
    4: (0, 255, 255),   # cls3 - 黄色
}
# =========================================================

os.makedirs(VIS_DIR, exist_ok=True)
os.makedirs(MASK_DIR, exist_ok=True)

# ================== 加载模型 ==================
model = YOLO(MODEL_PATH)

# ================== 推理 ==================
results = model.predict(
    source=IMG_DIR,
    imgsz=IMGSZ,
    conf=CONF_THRES,
    device=DEVICE,
    save=False,
    stream=False
)

# ================== 打开 CSV ==================
with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "image_name",
        "defect_id",
        "class_id",
        "confidence",
        "area(pixel)"
    ])

    # ================== 逐张图片处理 ==================
    for r in results:
        img_path = r.path
        img_name = os.path.basename(img_path)
        name_no_ext = os.path.splitext(img_name)[0]

        img = cv2.imread(img_path)
        vis_img = img.copy()

        # ---------- 没有检测到任何缺陷 ----------
        if r.masks is None:
            cv2.imwrite(os.path.join(VIS_DIR, img_name), vis_img)
            continue

        masks = r.masks.data.cpu().numpy()   # (N, H, W)
        cls_ids = r.boxes.cls.cpu().numpy()  # (N,)
        confs = r.boxes.conf.cpu().numpy()   # (N,)

        # ================== 单个缺陷处理 ==================
        for i, mask in enumerate(masks):
            # ---------- mask 二值化 ----------
            binary = (mask > 0.5).astype(np.uint8)

            # resize 回原图尺寸（非常关键）
            binary = cv2.resize(
                binary,
                (img.shape[1], img.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )

            area = int(binary.sum())

            cls_id = int(cls_ids[i])
            conf = float(confs[i])

            # ---------- 保存 mask ----------
            mask_path = os.path.join(
                MASK_DIR, f"{name_no_ext}_defect{i}_cls{cls_id}.png"
            )
            cv2.imwrite(mask_path, binary * 255)

            # ---------- 写 CSV ----------
            writer.writerow([
                img_name,
                i,
                cls_id,
                conf,
                area
            ])

            # ---------- 可视化 ----------
            color = CLASS_COLORS.get(cls_id, (255, 255, 255))

            overlay = vis_img.copy()
            overlay[binary == 1] = color
            vis_img = cv2.addWeighted(vis_img, 0.7, overlay, 0.3, 0)

            # ---------- 标注类别（推荐，论文友好） ----------
            ys, xs = np.where(binary == 1)
            if len(xs) > 0:
                cx = int(xs.mean())
                cy = int(ys.mean())
                cv2.putText(
                    vis_img,
                    f"cls{cls_id}",
                    (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

        # ---------- 保存可视化结果 ----------
        cv2.imwrite(os.path.join(VIS_DIR, img_name), vis_img)

print("✅ 推理完成，结果已保存到:", OUT_DIR)
