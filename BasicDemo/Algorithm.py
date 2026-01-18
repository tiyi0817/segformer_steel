import cv2
import matplotlib.pyplot as plt
import numpy as np
import math
import os

romanovsky_005 = {
    4: 4.97,
    5: 3.56,
    6: 3.04,
    7: 2.78,
    8: 2.62,
    9: 2.51,
    10: 2.43,
    11: 2.37,
    12: 2.33,
    13: 2.29,
    14: 2.26,
    15: 2.24
}

char_location_list = {
    0: 38,
    1: 91,
    2: 183,
    3: 235,
    4: 287,
    5: 339,
    6: 391,
    7: 443
}
standard_char_width = 52
bin_n = 16
# 处理算法
def caijian(image):
    # 查找轮廓
    contours, hierarchy = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    words = []
    word_images = []
    img_word = None
    # 对所有轮廓逐一操作
    for item in contours:
        word = []
        rect = cv2.boundingRect(item)
        x = rect[0]
        y = rect[1]
        weight = rect[2]
        height = rect[3]
        area = cv2.contourArea(item)
        word.append(x)
        word.append(y)
        word.append(weight)
        word.append(height)
        word.append(area)
        words.append(word)
    # 排序，车牌号有顺序。words是一个嵌套列表
    words = sorted(words, key=lambda s: s[0])
    i = 0
    # word中存放轮廓的起始点和宽高
    for word in words:
        # 筛选字符的轮廓
            i = i + 1
            if word[2] < 15:
                if (word[0] - word[2]) > 0:
                    splite_image = image[word[1]:word[1] + word[3], word[0] - word[2]:word[0] + word[2] * 2]
                else:
                    splite_image = image[word[1]:word[1] + word[3], word[0]:word[0] + word[2] * 3]
            else:
                splite_image = image[word[1]:word[1] + word[3], word[0]:word[0] + word[2]]
                # cv2.imshow('ssss',splite_image)
                # cv2.waitKey(0)
            # plt.imshow(splite_image, cmap="gray")
            # plt.axis("off")  # 显式启用坐标轴（默认是开的）
            # plt.show()
            # cv2.imshow('111'+str(i),splite_image)
            # cv2.waitKey(0)
            word_images.append(splite_image)
            if i == 1:
                img_word = splite_image
            else:
                if img_word.shape[0] != splite_image.shape[0]:
                    max_height = max(img_word.shape[0], splite_image.shape[0])

                    # 填充 img_word 或 splite_image
                    img_word = np.pad(img_word, ((0, max_height - img_word.shape[0]), (0, 0)), mode='constant',
                                      constant_values=0)
                    splite_image = np.pad(splite_image, ((0, max_height - splite_image.shape[0]), (0, 0)),
                                          mode='constant', constant_values=0)

                # 进行拼接
                img_word = np.hstack((img_word, splite_image))
    # if img_word is not None:
    #
    #     cv2.imshow('img_word', img_word)
    #     cv2.waitKey(0)

    return word_images
SZ = 20
affine_flags = cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR
def deskew(img):
    m = cv2.moments(img)
    if abs(m['mu02']) < 1e-2:
        return img.copy()
    skew = m['mu11']/m['mu02']
    M = np.float32([[1, skew, -0.5*SZ*skew], [0, 1, 0]])
    img = cv2.warpAffine(img,M,(SZ, SZ),flags=affine_flags)
    return img

def svm_predict(image_in,svm):

    img = image_in.copy()
    # 获取原始尺寸
    h, w = img.shape[:2]

    # 计算 x 方向的缩放比例，保持纵横比
    new_height = 20
    scale = new_height / h
    new_width = int(w * scale)
    # 进行缩放
    resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
    # 如果缩放后的宽度小于 20，则需要填充
    final_width = 20
    if new_width < final_width:
        padding = (final_width - new_width) // 2  # 计算左右填充的像素数
        left_pad = padding
        right_pad = final_width - new_width - left_pad
        resized_img = cv2.copyMakeBorder(resized_img, 0, 0, left_pad, right_pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    resized_img = deskew(resized_img)
    # cv2.imshow('resize',resized_img)
    # cv2.waitKey(0)

    hog_data = []
    test_data = hog(resized_img)
    hog_data.append(test_data)
    data = np.float32(hog_data)
    import pickle

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    data = scaler.transform(data)
    result = svm.predict(data)[1]
    return result[0][0]

def hog(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(gx, gy)
    bins = np.int32(bin_n*ang/(2*np.pi))    # quantizing binvalues in (0...16)
    bin_cells = bins[:10,:10], bins[10:,:10], bins[:10,10:], bins[10:,10:]
    mag_cells = mag[:10,:10], mag[10:,:10], mag[:10,10:], mag[10:,10:]
    hists = [np.bincount(b.ravel(), m.ravel(), bin_n) for b, m in zip(bin_cells, mag_cells)]
    hist = np.hstack(hists)     # hist is a 64 bit vector
    return hist

def location_prediction(image, accurate_location, shape, unit_vector):
    """
    通过已经定位的字符预测其他字符位置进行裁剪
    :param accurate_location: 矩形中心点
    :param shape_list: 矩形边长
    """
    sorted_points = sorted(accurate_location, key=lambda p: p[0])

    # 假设点集是 NumPy 数组
    points = np.array(sorted_points)
    # 计算相邻点的距离
    distances = list(np.linalg.norm(points[1:] - points[:-1], axis=1))
    _,distances = mark_data(distances,len(distances))
    mean_distance = np.mean(distances)
    avg_width, avg_height = shape
    # 计算比例尺: 图像中的字符宽度 / 标准字符宽度
    scale = mean_distance / standard_char_width  # 比例尺
    dx = (char_location_list[0] - char_location_list[1]) * scale  # 计算在x轴上的相对距离

    # 计算沿着直线的平移量
    dx_line = dx * unit_vector[0]
    dy_line = dx * unit_vector[1]

    # 计算预测的下一个字符位置
    next_x = sorted_points[0][0] + dx_line
    next_y = sorted_points[0][1] + dy_line

    x0 = int(next_x - avg_width / 2)-3
    x1 = int(next_x + avg_width / 2)+3
    y0 = int(next_y - avg_height / 2)
    y1 = int(next_y + avg_height / 2)
    if x0 < 0:
        x0 = 0
    # 强制将avg_height和avg_weight转换为整数
    image_out = image[y0:y1,
                x0:x1]
    # cv2.imshow('out', image_out)
    # cv2.waitKey(0)
    return image_out,(next_x,next_y)

def solve_equ(center, k, d):
    """
    求解直线方程
    :param center: 直线外一点
    :param k: 直线斜率
    :param d: 点到直线距离
    :return: 直线截距
    """
    x, y = center
    alpha = d * np.sqrt(k ** 2 + 1)
    c0 = alpha - k * x + y
    c1 = 0 - alpha -k * x + y
    if k > 0:
        c = c1
        c1 = c0
        c0 = c
    return float(c0), float(c1)

def gross_error(data_list, alpha=0.05):
    """
    剔除测量值中的一个包含粗大误差的值
    :param data_list: 待处理数据
    :param alpha: 显著度
    :return:剔除一个误差后的数据
    """
    n = len(data_list)
    if n < 4:
        raise ValueError("罗曼诺夫斯基准则适用于 3 ≤ n 的小样本数据")
    for j in range(0, len(data_list), 1):  # 遍历每一个值
        data_origin = data_list.copy()
        del data_origin[j]
        data_array = np.array(data_origin)
        mean_array = np.mean(data_array)  # 求均值
        std_x = np.std(data_array, ddof=0)  # 求标准差
        r_value = np.abs(data_list[j] - mean_array)
        if r_value > romanovsky_005[n] * std_x:
            return data_origin, j, data_list[j]  # 返回剔除误差后的值及索引
    return data_list, None, None  # 返回原值

def mark_data(data_list, max_limit):
    """
    建立打分表
    :param data_list: 待打分数据
    :param max_limit: 最小打分限制
    :return: 打分表
    """
    mark_list = [0] * len(data_list)
    mark_number = 0
    processed_data = []
    data_process = data_list.copy()
    while True:
        if mark_number >= max_limit or len(data_process) < 4:
            break
        processed_data, idx, error_data = gross_error(data_process)
        data_process = processed_data
        if error_data is None:
            break
        else:
            mark_number += 1

    for i, val in enumerate(data_list):
        if val not in data_process:
            mark_list[i] = 1  # 标记被剔除的异常值

    return np.array(mark_list), processed_data


def min_rect(image_in):
    image = image_in.copy()
    image_show = image_in.copy()
    filtered_points = []  # 用于保存筛选后的顶点
    filtered_center = []
    words = []
    contours, hierarchy = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for item in contours:
        word = []
        rect = cv2.minAreaRect(item)
        width, height = rect[1]
        center = rect[0]
        if width > height:
            long_side = width
            short_side = height
        else:
            long_side = height
            short_side = width
        area = cv2.contourArea(item)
        box = cv2.boxPoints(rect)
        box = np.int32(box)  # 确保数据类型为 int0
        word.append(short_side)
        word.append(long_side)
        word.append(area)
        word.append(box)  # 保存矩形的四个点
        word.append(center)
        words.append(word)  # 添加到 words 列表中

    # 筛选符合条件的矩形
    filtered_words = []
    for word in words:
        width, height, area, box, center = word
        # 筛选字符的轮廓
        # if ((width * 1.5) < height < (width * 6)) and (image.size / 60 < area < image.size / 10):
        filtered_words.append(word)  # 保存符合条件的矩形
        filtered_points.extend(box)  # 将矩形的顶点添加到筛选后的顶点列表
        filtered_center.append(center)
        cv2.drawContours(image_show, [box], 0, 255, 1)
    cv2.imshow('ss',image_show)
    cv2.waitKey(0)
    # 获取x坐标
    x_coords = [center[0] for center in filtered_center]
    if not x_coords:
        return image
    # 找到最右边的矩形
    rightmost_x = max(x_coords)
    rightmost_index = x_coords.index(rightmost_x)
    rightmost_corners = filtered_words[rightmost_index][3]  # 提取矩形的四个角

    # print(rightmost_corners)
    # 找到最左边的矩形
    leftmost_x = min(x_coords)
    leftmost_index = x_coords.index(leftmost_x)
    leftmost_corners = filtered_words[leftmost_index][3]  # 提取矩形的四个角

    # print(leftmost_corners)
    points_right = np.array(rightmost_corners)
    # 提取 x 和 y 坐标
    x_coords = points_right[:, 0]
    y_coords = points_right[:, 1]

    # 找到 x 上最大的两个值的索引
    max_x_indices = np.argsort(x_coords)[-2:]  # 获取最大两个 x 坐标的索引

    # 根据 y 坐标区分右上角和右下角
    right_top = points_right[max_x_indices[1]] if y_coords[max_x_indices[1]] > y_coords[max_x_indices[0]] else \
    points_right[
        max_x_indices[0]]
    right_bottom = points_right[max_x_indices[0]] if y_coords[max_x_indices[0]] < y_coords[max_x_indices[1]] else \
    points_right[
        max_x_indices[1]]

    # print(right_top,right_bottom)
    points_right = np.array(leftmost_corners)
    # 提取 x 和 y 坐标
    x_coords = points_right[:, 0]
    y_coords = points_right[:, 1]

    # 找到 x 上最大的两个值的索引
    min_x_indices = np.argsort(x_coords)[:2]
    left_top = points_right[min_x_indices[1]] if y_coords[min_x_indices[1]] > y_coords[min_x_indices[0]] else \
    points_right[
        min_x_indices[0]]
    left_bottom = points_right[min_x_indices[0]] if y_coords[min_x_indices[0]] < y_coords[min_x_indices[1]] else \
    points_right[
        min_x_indices[1]]
    # print(left_top,left_bottom)
    rect_width = 480
    rect_height = 140

    pts2 = np.float32([
        [0, 0],
        [rect_width, 0],
        [rect_width, rect_height],
        [0, rect_height]
    ])

    # 生成透视变换矩阵
    M = cv2.getPerspectiveTransform(np.array([left_bottom, right_bottom, right_top, left_top], dtype=np.float32), pts2)

    # 透视变换
    dst = cv2.warpPerspective(image, M, (rect_width, rect_height))
    # cv2.imshow('ddd',dst)
    # cv2.waitKey(0)
    return dst

def rotate_bound(image, angle):
    # grab the dimensions of the image and then determine the
    # center
    (h, w) = image.shape[:2]
    (cX, cY) = (w / 2, h / 2)

    # grab the rotation matrix (applying the negative of the
    # angle to rotate clockwise), then grab the sine and cosine
    # (i.e., the rotation components of the matrix)
    M = cv2.getRotationMatrix2D((cX, cY), angle, 1.0)
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])

    # compute the new bounding dimensions of the image
    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))

    # adjust the rotation matrix to take into account translation
    M[0, 2] += (nW / 2) - cX
    M[1, 2] += (nH / 2) - cY

    # perform the actual rotation and return the image
    return cv2.warpAffine(image, M, (nW, nH))

def illum(img):
    # img = cv2.imread("test2.jpg")
    # img = img[532:768, 0:512]
    img_bw = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(img_bw, 180, 255, 0)[1]
    cv2.imshow('thresh',thresh)
    cv2.waitKey(0)
    cnts,hr = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_zero = np.zeros(img.shape, dtype=np.uint8)
    # img[thresh == 255] = 150
    for cnt in cnts:
        x, y, w, h = cv2.boundingRect(cnt)
        img_zero[y:y + h, x:x + w] = 255
    # cv2.imshow("mask", mask)
    mask = img_zero
    # cv2.imshow("mask", mask)
    result = cv2.illuminationChange(img, mask, alpha=1.5, beta=1.5)
    cv2.imshow("result", result)
    cv2.waitKey(0)
    return result

def remove_highlight(src):
    # 转换为灰度图
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

    # 直方图均衡化
    gray = cv2.equalizeHist(gray)

    # 二值化，大于210的设为白色（高光区域）
    _, threshmat = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY)
    # 获取图像的尺寸
    height, width = src.shape[:2]

    # 设置框架的行数和列数
    num_rows = 5
    num_cols = 9
    row_height = height // num_rows
    col_width = width // num_cols

    # 绘制横向框架
    for i in range(1, num_rows):
        cv2.line(threshmat, (0, i * row_height), (width, i * row_height), (0, 255, 0), 2)

    # 绘制纵向框架
    for j in range(1, num_cols):
        cv2.line(threshmat, (j * col_width, 0), (j * col_width, height), (0, 255, 0), 2)
    # cv2.imshow('src',threshmat)
    # cv2.waitKey(0)
    # 查找高亮区域轮廓
    contours, _ = cv2.findContours(threshmat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 创建掩码
    mask = np.zeros(src.shape[:2], dtype=np.uint8)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)
        # cv2.drawContours(mask,[cnt],-1,255,thickness=cv2.FILLED)
    # cv2.imshow('re',mask)
    # cv2.waitKey(0)
    # 去高光
    dst = cv2.illuminationChange(src, mask, alpha=2, beta=2)
    # cv2.imshow('dst',dst)
    # cv2.waitKey(0)
    return dst

def fensui(image_in):
    """
    打碎汉字
    :param image: 包含汉字的图像（黑字白底）
    :return: 汉字粉碎后图像
    """
    image = image_in.copy()
    kernelXY = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2))
    img_close = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernelXY, iterations=2)  # 横向闭操作

    kernelXY = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    img_close = cv2.morphologyEx(img_close, cv2.MORPH_OPEN, kernelXY, iterations=1)  # 纵向开操作

    img_close = 255 - img_close  # 颜色反转
    # 颜色反转，突出字符
    # 中值滤波去除一些小噪声
    img_close = cv2.medianBlur(img_close, 5)
    cv2.imshow('asasa',img_close)
    cv2.waitKey(0)
    contours, hierarchy = cv2.findContours(img_close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_list = []
    for item in contours: # 获取面积列表
        x, y, weight, height = cv2.boundingRect(item)
        area = weight * height
        print(area)

        if area < 600:  # 去除小噪声对最小二乘的干扰
            cv2.drawContours(img_close, [item], -1, (0, 0, 0), thickness=cv2.FILLED)
        else:
            area_list.append(area)
    # cv2.imshow('after_process', img_close)
    # cv2.waitKey(0)
    processed_list,_ = mark_data(area_list,len(area_list) - 7) # 标记有问题的数据
    print(processed_list)
    contours, hierarchy = cv2.findContours(img_close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for i,mark in enumerate(processed_list):
        item = contours[i]
        if mark:
            cv2.drawContours(img_close, [item], -1, (0, 0, 0), thickness=cv2.FILLED)
    # cv2.imshow('after_second_process',img_close)
    # cv2.waitKey(0)

    return img_close

def fensui2(image_in):
    """
    打碎汉字
    :param image: 包含汉字的图像（黑字白底）
    :return: 汉字粉碎后图像
    """
    image = image_in.copy()
    kernelXY = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
    img_close = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernelXY, iterations=2)  # 横向闭操作

    kernelXY = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    img_close = cv2.morphologyEx(img_close, cv2.MORPH_OPEN, kernelXY, iterations=1)  # 纵向开操作

    img_close = 255 - img_close  # 颜色反转
    cv2.waitKey(0)
    # 颜色反转，突出字符
    # 中值滤波去除一些小噪声
    img_close = cv2.medianBlur(img_close, 5)
    # cv2.imshow('before_process',img_close)
    # cv2.waitKey(0)
    contours, hierarchy = cv2.findContours(img_close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_list = []
    y_list = []
    ratio_list = []
    weight_list = []
    height_list = []
    for item in contours: # 获取面积列表
        x, y, weight, height = cv2.boundingRect(item)
        area = weight * height
        ratio = weight / height
        # print(area)

        if area < 600:  # 去除小噪声对最小二乘的干扰
            cv2.drawContours(img_close, [item], -1, (0, 0, 0), thickness=cv2.FILLED)
        else:
            area_list.append(area)
            y_list.append(y)
            ratio_list.append(ratio)
            weight_list.append(weight)
            height_list.append(height)

    import pandas as pd

    # 创建 DataFrame（表格结构）
    df = pd.DataFrame({
        '面积': area_list,
        'y轴坐标': y_list,
        '长宽比': weight_list,
        '长度':weight_list,
        '宽度':height_list
    })


    # df.to_excel("output.xlsx", index=False, engine='openpyxl')

    # cv2.imshow('after_process', img_close)
    # cv2.waitKey(0)
    n = len(area_list) - 7
    if len(area_list) > 15 or len(area_list) < 4:
        return None
    processed_area_list,_ = mark_data(area_list,n) # 标记有问题的数据
    processed_y_list,_ = mark_data(y_list,n)
    processed_ratio_list,_ = mark_data(ratio_list,n)
    processed_weight_list,_ = mark_data(weight_list,n)
    processed_height_list,_ = mark_data(height_list,n)

    processed_list = processed_y_list + processed_ratio_list + processed_area_list + processed_height_list + processed_weight_list

    contours, hierarchy = cv2.findContours(img_close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for i,mark in enumerate(processed_list):
        item = contours[i]
        if mark >= 3:
            cv2.drawContours(img_close, [item], -1, (0, 0, 0), thickness=cv2.FILLED)
    cv2.imshow('after_second_process',img_close)
    cv2.waitKey(0)

    return img_close

def adaptive_otsu(image, block_size):
    """
    自适应大津法分割图像

    :param image: 输入灰度图像
    :param block_size: 分块大小（必须是奇数）
    :return: 分割后的二值图像
    """
    # 确保输入图像为灰度图
    if len(image.shape) != 2:
        raise ValueError("输入图像必须是灰度图像")
    # 图像尺寸
    h, w = image.shape
    # 初始化输出图像
    binary = np.zeros_like(image, dtype=np.uint8)
    i = 0
    # 遍历每个块
    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            # 确定块的范围
            y_end = min(y + block_size, h)
            x_end = min(x + block_size, w)

            # 提取图像块
            block = image[y:y_end, x:x_end]
            i += 1
            # 在当前块上应用大津法
            _, block_binary = cv2.threshold(block, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            # 将分割结果放回输出图像
            binary[y:y_end, x:x_end] = block_binary

    return binary


def gamma(img, gamma):  # gamma函数处理
    gamma_table = [np.power(x / 255.0, gamma) * 255.0 for x in range(256)]  # 建立映射表
    gamma_table = np.round(np.array(gamma_table)).astype(np.uint8)  # 颜色值为整数
    return cv2.LUT(img, gamma_table)  # 图片颜色查表。另外可以根据光强（颜色）均匀化原则设计自适应算法。


def gamma_trans(img, img_gray):
    mean = np.mean(img_gray)
    gamma_val = math.log10(0.5) / math.log10(mean / 255)  # 公式计算gamma

    image_gamma_correct = gamma(img, gamma_val)  # gamma变换
    return image_gamma_correct


def eliminate_error(image_in):
    """
    剔除粗大误差
    """
    area_weight = 0
    distance_weight = 0.3
    image = image_in.copy()
    contours, hierarchy = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    location_list = []
    contours = list(contours)  # 强制转换为列表
    for item in contours:
        location = []
        x, y, weight, height = cv2.boundingRect(item)
        area = weight * height
        M = cv2.moments(item)
        try:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
        except ZeroDivisionError:
            cx = x + weight / 2
            cy = y - height / 2
        if area < image.size / 20:  # 去除小噪声对最小二乘的干扰
            cv2.drawContours(image, [item], -1, (0, 0, 0), thickness=cv2.FILLED)
            continue
        location.append(cx)
        location.append(cy)
        location.append(area)
        location_list.append(location)

    while True:
        x_coords = [location[0] for location in location_list]
        y_coords = [location[1] for location in location_list]
        area = [location[2] for location in location_list]
        coefficients = np.polyfit(x_coords, y_coords, 1)  # 一阶拟合
        k, b = coefficients

        distance_list = []
        for location in location_list:
            x = location[0]
            y = location[1]

            distance = abs(k * x - y + b) / np.sqrt(k ** 2 + 1)
            distance_list.append(distance)

        # 归一化
        normalized_area = [0 for data in area]
        normalized_distance = [(data - min(distance_list)) / (max(distance_list) - min(distance_list)) for data in
                               distance_list]
        # 面积最大、距离最小为最优
        final_data = []
        for i in range(0, len(distance_list), 1):
            data = normalized_area[i] * area_weight - normalized_distance[i] * distance_weight
            final_data.append(data)

        max_value = min(final_data)
        max_idx = final_data.index(max_value)
        if len(distance_list) > 9:
            cv2.drawContours(image, [contours[max_idx]], -1, (0, 0, 0), thickness=cv2.FILLED)
            del distance_list[max_idx]
            del location_list[max_idx]
            contours.pop(max_idx)
        else:
            break

    # cv2.imshow('image_error', image)
    # cv2.waitKey(0)
    return image_in - image


def hsv_pixel_count(image, road, up, low, pltshow):
    """
    统计特定颜色区间内像素数量
    :param pltshow: 是否计算直方图
    :param image: 图像
    :param up: HSV通道上限
    :param low: HSV通道下限
    """
    img_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # 提取hsv中H通道数据
    if road == 'h':
        h = img_hsv[:, :, 0].ravel()
        rd = h
        # 直方图显示
        if pltshow:
            plt.hist(rd, 180, [0, 180])
            plt.xlabel("H")  # 设置 x 轴名称
            plt.ylabel("Times")  # 设置 y 轴名称
            plt.show()
    else:
        if road == 's':
            s = img_hsv[:, :, 1].ravel()
            rd = s
            # 直方图显示
            if pltshow:
                plt.hist(rd, 255, [0, 255])
                plt.show()
        else:
            if road == 'v':
                v = img_hsv[:, :, 2].ravel()
                rd = v
                # 直方图显示
                if pltshow:
                    plt.hist(rd, 255, [0, 255])
                    plt.show()

    # 使用条件筛选出特定范围的像素
    mask = (rd >= low) & (rd <= up)
    all = np.sum((rd > 0))
    # 统计符合条件的像素数量
    pixel_count = np.sum(mask)
    return pixel_count, all


def template_score(template, image):
    """
    模版匹配
    :param template:
    :param image:
    :return:
    """
    # 将模板进行格式转换
    template_img = cv2.imdecode(np.fromfile(template, dtype=np.uint8), 1)
    template_img = cv2.cvtColor(template_img, cv2.COLOR_RGB2GRAY)
    # 模板图像阈值化处理——获得黑白图
    ret, template_img = cv2.threshold(template_img, 0, 255, cv2.THRESH_OTSU)
    #     height, width = template_img.shape
    #     image_ = image.copy()
    #     image_ = cv2.resize(image_, (width, height))
    image_ = image.copy()
    image_ = 255 - image_
    # 获得待检测图片的尺寸
    height, width = image_.shape
    # 将模板resize至与图像一样大小
    template_img = cv2.resize(template_img, (width, height))
    # cv2.imshow('model',template_img)
    # cv2.waitKey(0)
    # 模板匹配，返回匹配得分
    result = cv2.matchTemplate(image_, template_img, cv2.TM_CCOEFF_NORMED)
    return result[0][0]
