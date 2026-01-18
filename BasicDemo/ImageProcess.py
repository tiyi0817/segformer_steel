import os

import numpy as np
import cv2
from Algorithm import *

# 流程函数
def line_process(name,image_in):
    src = image_in.copy()

    gray = cv2.cvtColor(image_in, cv2.COLOR_BGR2GRAY)

    # 中值滤波
    gray_blur = cv2.medianBlur(gray, 5)
    # 顶帽、底帽操作
    kernel_bg = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))

    tophat = cv2.morphologyEx(gray_blur, cv2.MORPH_TOPHAT, kernel_bg)
    blackhat = cv2.morphologyEx(gray_blur, cv2.MORPH_BLACKHAT, kernel_bg)

    # 同时兼顾亮划痕和暗划痕
    enhanced_bg = cv2.max(tophat, blackhat)

    # 增强线状结构
    kernel_0 = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    kernel_90 = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
    kernel_45 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    kernel_135 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    resp_0 = cv2.morphologyEx(enhanced_bg, cv2.MORPH_OPEN, kernel_0)
    resp_90 = cv2.morphologyEx(enhanced_bg, cv2.MORPH_OPEN, kernel_90)

    # 旋转核（45° 和 135°）
    kernel_45 = cv2.rotate(kernel_45, cv2.ROTATE_90_CLOCKWISE)
    kernel_135 = cv2.rotate(kernel_135, cv2.ROTATE_90_COUNTERCLOCKWISE)

    resp_45 = cv2.morphologyEx(enhanced_bg, cv2.MORPH_OPEN, kernel_45)
    resp_135 = cv2.morphologyEx(enhanced_bg, cv2.MORPH_OPEN, kernel_135)

    enhanced_line = cv2.max(
        cv2.max(resp_0, resp_90),
        cv2.max(resp_45, resp_135)
    )
    # show_image("enhanced_line", enhanced_line)
    # 大津法阈值分割
    _, binary = cv2.threshold(enhanced_line, 50, 255, cv2.THRESH_BINARY)
    # show_image("binary", binary)
    # 闭操作和开操作
    kernel_m = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_m, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_m, iterations=1)

    # 去除处理过程中引入的噪声
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue

        circularity = 4 * np.pi * area / (perimeter * perimeter)

        # 圆度阈值（关键）
        if circularity > 0.5:
            # 太圆 → 大概率是噪声
            cv2.drawContours(binary, [cnt], -1, 0, cv2.FILLED)

    # show_image("binary", binary)

    # 霍夫曼线变换
    lines = cv2.HoughLinesP(
        binary,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=170,
        maxLineGap=10
    )

    # 用于绘制和掩膜
    hough_mask = np.zeros_like(binary)
    hough = src.copy()
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]

            # 绘制直线
            cv2.line(hough_mask, (x1, y1), (x2, y2), 255, 2)
            cv2.line(hough, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # 显示结果
    # show_image(name+"_Result", hough)
    # show_image("Enhanced Background", enhanced_bg)
    # show_image("Line Enhanced", enhanced_line)
    # show_image("Binary", binary)
    # show_image(name+"_Result", combined)
    #
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return hough

def hole_process(name, image_in):
    src = image_in.copy()
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(2.0, (8, 8))
    gray = clahe.apply(gray)

    # 亮点一般灰度高，使用自适应阈值或固定阈值提取
    # 这里先尝试固定阈值，阈值可以根据实际调整
    _, thresh = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY_INV)
    # show_image("thresh",thresh)

    # 形态学操作，去除小噪声
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    # show_image("clean", clean)
    # 轮廓检测
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    holes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # 根据实际孔洞大小过滤噪声
        if 10 < area < 500:
            # 计算圆度判断是否为亮点孔洞，圆度 = 4*pi*area / perimeter^2
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
            # circularity = 4 * np.pi * area / (perimeter * perimeter)
            # if circularity > 0.6:  # 圆度阈值，0.6以上基本是圆形亮点
            holes.append(cnt)
            # 绘制孔洞轮廓
            cv2.drawContours(src, [cnt], -1, (0, 0, 255), 2)

            # 可以画个圆标记
            (x, y), radius = cv2.minEnclosingCircle(cnt)
            cv2.circle(src, (int(x), int(y)), int(radius), (0, 0, 255), 1)

    # 显示结果
    # show_image(name+"Result",src)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return src

def rust_process(name, image_in):
    src = image_in.copy()

    # 转HSV
    hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)

    # 锈迹颜色范围（红褐橙色调），需要根据实际光照调整
    lower_rust1 = np.array([0, 100, 50])
    upper_rust1 = np.array([15, 255, 255])
    lower_rust2 = np.array([160, 100, 50])
    upper_rust2 = np.array([179, 255, 255])

    # 分别提取两个红色区间，锈迹颜色一般偏红橙，结合起来
    mask1 = cv2.inRange(hsv, lower_rust1, upper_rust1)
    mask2 = cv2.inRange(hsv, lower_rust2, upper_rust2)
    mask = cv2.bitwise_or(mask1, mask2)

    # 形态学处理，去噪声，闭操作填充区域
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # 找锈迹轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rust_areas = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 500:  # 过滤小噪声，阈值可调
            rust_areas.append(cnt)
            # 画锈迹轮廓
            cv2.drawContours(src, [cnt], -1, (0, 0, 255), 2)

    # show_image(name+"Result", src)
    # cv2.imshow("Rust Mask", mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return src

def show_image(name,image):
    img = cv2.resize(image,None,fx = 0.3,fy = 0.3)
    cv2.imshow(name,img)
    cv2.waitKey(0)

if __name__ == "__main__":
    path = "D:\PycharmProjects\MVS_Basic_Demo\TestImages/fe0.bmp"
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    filename = os.path.basename(path)

    line_process(filename, image)
    # hole_process(filename, image)
    cv2.waitKey(0)

