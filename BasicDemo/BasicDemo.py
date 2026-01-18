# -*- coding: utf-8 -*-
"""
本文件是基于 PyQt5 + 海康 MVS SDK 的相机图形化控制主程序。
主要功能包括：
1）枚举并显示当前可用的工业相机设备
2）打开/关闭相机，启动/停止取流
3）设置与获取曝光、增益、帧率等关键参数
4）支持连续模式与软件触发模式
5）实时显示图像并支持手动保存 BMP 图像

该文件主要负责 UI 逻辑与 SDK 封装类 CameraOperation 的交互，
不直接涉及底层取图细节。
"""
import imghdr
import os.path
import json

from PyQt5.QtWidgets import *

# 相机操作封装类（已对 SDK 调用进行了二次封装）
from CamOperation_class import CameraOperation

# 海康 MVS SDK 相关接口与常量定义
from MvImport.MvCameraControl_class import *
from MvImport.MvErrorDefine_const import *
from MvImport.CameraParams_header import *

# Qt Designer 生成的 UI 文件
from BasicWindow import MainWindow
from Img_Window import ImgWindow
# 图像处理算法
from ImageProcess import *
from Deeplearn import *

# -----------------------------
# 字符串解析工具函数
# -----------------------------

def TxtWrapBy(start_str, end, all):
    """
    从字符串中提取位于 start_str 与 end 之间的内容
    主要用于从下拉框文本中解析设备索引号
    例如："[0]GigE: Camera" -> 0
    """
    start = all.find(start_str)
    if start >= 0:
        start += len(start_str)
        end = all.find(end, start)
        if end >= 0:
            return all[start:end].strip()


# -----------------------------
# 错误码显示工具函数
# -----------------------------

def ToHexStr(num):
    """
    将 SDK 返回的整数错误码转换为 16 进制字符串，
    便于与官方文档中的错误码进行比对
    """
    chaDic = {10: 'a', 11: 'b', 12: 'c', 13: 'd', 14: 'e', 15: 'f'}
    hexStr = ""

    # SDK 错误码可能为负数，需要先转换为无符号 32 位
    if num < 0:
        num = num + 2 ** 32

    while num >= 16:
        digit = num % 16
        hexStr = chaDic.get(digit, str(digit)) + hexStr
        num //= 16

    hexStr = chaDic.get(num, str(num)) + hexStr
    return hexStr


# -------- 全局状态变量 --------
deviceList = MV_CC_DEVICE_INFO_LIST()   # 枚举到的设备列表
cam = MvCamera()                        # 相机对象（SDK 句柄）
nSelCamIndex = 0                        # 当前选择的相机索引
obj_cam_operation = None                # CameraOperation 实例
isOpen = False                          # 相机是否已打开
isGrabbing = False                      # 是否正在取流
isCalibMode = True                     # 是否为标定模式（保留接口）
isRead = False
img_waiting_process = None
img_after_process = None
filename = None
cls_model = None
seg_model = None
overlay = None

# -----------------------------
# ctypes 字符数组安全解码函数
# -----------------------------
def decoding_char(ctypes_char_array):
    """
    从 ctypes 的 char 数组中安全解码字符串。
    由于 SDK 返回的字符串可能存在编码差异，
    这里依次尝试多种常见编码方式。
    """
    byte_str = memoryview(ctypes_char_array).tobytes()

    # 在第一个 '\0' 处截断，防止多余脏数据
    null_index = byte_str.find(b'\x00')
    if null_index != -1:
        byte_str = byte_str[:null_index]

    for encoding in ['gbk', 'utf-8', 'latin-1']:
        try:
            return byte_str.decode(encoding)
        except UnicodeDecodeError:
            continue

    # 所有编码失败时，使用替代策略强制解码
    return byte_str.decode('latin-1', errors='replace')


# -----------------------------
# 枚举相机设备
# -----------------------------
def enum_devices():
    """
    调用 SDK 枚举当前系统中所有可用的工业相机，
    并将设备信息填充到下拉框中供用户选择。
    """
    global deviceList

    deviceList = MV_CC_DEVICE_INFO_LIST()

    # 同时支持 GigE / USB / CameraLink / CXP / XoF
    n_layer_type = (MV_GIGE_DEVICE | MV_USB_DEVICE |
                    MV_GENTL_CAMERALINK_DEVICE |
                    MV_GENTL_CXP_DEVICE | MV_GENTL_XOF_DEVICE)

    ret = MvCamera.MV_CC_EnumDevices(n_layer_type, deviceList)
    if ret != 0:
        QMessageBox.warning(mainWindow, "Error",
                            "Enum devices fail! ret=" + ToHexStr(ret),
                            QMessageBox.Ok)
        return ret

    if deviceList.nDeviceNum == 0:
        QMessageBox.warning(mainWindow, "Info", "Find no device", QMessageBox.Ok)
        return ret

    print(f"Find {deviceList.nDeviceNum} devices!")
    devList = []

    # 遍历所有枚举到的设备，分别解析信息
    for i in range(deviceList.nDeviceNum):
        mvcc_dev_info = cast(deviceList.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents

        # GigE 相机
        if mvcc_dev_info.nTLayerType in (MV_GIGE_DEVICE, MV_GENTL_GIGE_DEVICE):
            user_defined_name = decoding_char(mvcc_dev_info.SpecialInfo.stGigEInfo.chUserDefinedName)
            model_name = decoding_char(mvcc_dev_info.SpecialInfo.stGigEInfo.chModelName)

            # IP 地址需要手动拆分
            ip = mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp
            nip1 = (ip >> 24) & 0xff
            nip2 = (ip >> 16) & 0xff
            nip3 = (ip >> 8) & 0xff
            nip4 = ip & 0xff

            devList.append(
                f"[{i}]GigE: {user_defined_name} {model_name}"
                f"({nip1}.{nip2}.{nip3}.{nip4})"
            )

        # USB 相机
        elif mvcc_dev_info.nTLayerType == MV_USB_DEVICE:
            user_defined_name = decoding_char(mvcc_dev_info.SpecialInfo.stUsb3VInfo.chUserDefinedName)
            model_name = decoding_char(mvcc_dev_info.SpecialInfo.stUsb3VInfo.chModelName)
            serial = decoding_char(mvcc_dev_info.SpecialInfo.stUsb3VInfo.chSerialNumber)

            devList.append(f"[{i}]USB: {user_defined_name} {model_name}({serial})")

        # 其余接口类型统一处理（CameraLink / CXP / XoF）
        else:
            devList.append(f"[{i}]Other Device")

    ui.ComboDevices.clear()
    ui.ComboDevices.addItems(devList)
    ui.ComboDevices.setCurrentIndex(0)


# -----------------------------
# 打开相机设备
# -----------------------------
def open_device():
    global obj_cam_operation, isOpen

    if isOpen:
        QMessageBox.warning(mainWindow, "Error", "Camera is already running!", QMessageBox.Ok)
        return MV_E_CALLORDER

    index = ui.ComboDevices.currentIndex()
    if index < 0:
        QMessageBox.warning(mainWindow, "Error", "Please select a camera!", QMessageBox.Ok)
        return MV_E_CALLORDER

    obj_cam_operation = CameraOperation(cam, deviceList, index)
    ret = obj_cam_operation.Open_device()
    if ret != MV_OK:
        QMessageBox.warning(mainWindow, "Error",
                            "Open device failed ret=" + ToHexStr(ret),
                            QMessageBox.Ok)
        return ret

    set_continue_mode()
    get_param()
    isOpen = True
    enable_controls()


# -----------------------------
# 开始取流
# -----------------------------
def start_grabbing():
    global isGrabbing
    ret = obj_cam_operation.Start_grabbing(ui.widgetDisplay.winId())
    if ret != MV_OK:
        QMessageBox.warning(mainWindow, "Error",
                            "Start grabbing failed ret=" + ToHexStr(ret),
                            QMessageBox.Ok)
        return ret

    isGrabbing = True
    enable_controls()


# -----------------------------
# 停止取流
# -----------------------------
def stop_grabbing():
    global isGrabbing
    ret = obj_cam_operation.Stop_grabbing()
    if ret != MV_OK:
        QMessageBox.warning(mainWindow, "Error",
                            "Stop grabbing failed ret=" + ToHexStr(ret),
                            QMessageBox.Ok)
        return ret

    isGrabbing = False
    enable_controls()


# -----------------------------
# 关闭相机
# -----------------------------
def close_device():
    global isOpen, isGrabbing
    if isOpen:
        obj_cam_operation.Close_device()
    isOpen = False
    isGrabbing = False
    enable_controls()


# -----------------------------
# 触发模式设置
# -----------------------------
def set_continue_mode():
    obj_cam_operation.Set_trigger_mode(False)
    ui.radioContinueMode.setChecked(True)
    ui.radioTriggerMode.setChecked(False)
    ui.bnSoftwareTrigger.setEnabled(False)


def set_software_trigger_mode():
    obj_cam_operation.Set_trigger_mode(True)
    ui.radioContinueMode.setChecked(False)
    ui.radioTriggerMode.setChecked(True)
    ui.bnSoftwareTrigger.setEnabled(isGrabbing)


def trigger_once():
    obj_cam_operation.Trigger_once()

# -----------------------------
# 参数获取与设置
# -----------------------------
def is_float(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def get_param():
    ret = obj_cam_operation.Get_parameter()
    if ret != MV_OK:
        QMessageBox.warning(mainWindow, "Error",
                            "Get param failed ret=" + ToHexStr(ret),
                            QMessageBox.Ok)
        return

    ui.edtExposureTime.setText(f"{obj_cam_operation.exposure_time:.2f}")
    ui.edtGain.setText(f"{obj_cam_operation.gain:.2f}")
    ui.edtFrameRate.setText(f"{obj_cam_operation.frame_rate:.2f}")


def set_param():
    frame_rate = ui.edtFrameRate.text()
    exposure = ui.edtExposureTime.text()
    gain = ui.edtGain.text()

    if not (is_float(frame_rate) and is_float(exposure) and is_float(gain)):
        QMessageBox.warning(mainWindow, "Error", "Invalid parameter value", QMessageBox.Ok)
        return MV_E_PARAMETER

    obj_cam_operation.Set_parameter(frame_rate, exposure, gain)


# -----------------------------
# 图像保存
# -----------------------------
def save_bmp():
    ret = obj_cam_operation.Save_Bmp()
    if ret != MV_OK:
        QMessageBox.warning(mainWindow, "Error",
                            "Save BMP failed ret=" + ToHexStr(ret),
                            QMessageBox.Ok)
    else:
        temp_img = cv2.imread("temp.bmp",cv2.IMREAD_UNCHANGED)
        path, _ = QFileDialog.getSaveFileName(
            None,
            "保存图像文件",
            "",
            "Bitmap Files (*.bmp);;JPEG Files (*.jpg);;PNG Files (*.png);;All Files (*)"
        )

        if not path:
            return  # 用户取消
        else:
            cv2.imwrite(path, temp_img)
            os.remove("temp.bmp")

def Save_Img():
    global img_waiting_process
    path, _ = QFileDialog.getSaveFileName(
        None,
        "保存图像文件",
        "",
        "Bitmap Files (*.bmp);;JPEG Files (*.jpg);;PNG Files (*.png);;All Files (*)"
    )

    if not path:
        return  # 用户取消
    else:
        if img_after_process is not None:
            cv2.imwrite(path, img_after_process)
            # os.remove("temp.bmp")
# -----------------------------
# UI 控件状态管理
# -----------------------------
def enable_controls():
    ui.groupGrab.setEnabled(isOpen)
    ui.groupParam.setEnabled(isOpen)
    ui.ImageProcess.setEnabled(True)

    ui.bnOpen.setEnabled(not isOpen)
    ui.bnClose.setEnabled(True)
    ui.bnStart.setEnabled(isOpen and not isGrabbing)
    ui.bnStop.setEnabled(isOpen and isGrabbing)
    ui.bnSaveImage.setEnabled(isOpen and isGrabbing)
    ui.bnSoftwareTrigger.setEnabled(isGrabbing and ui.radioTriggerMode.isChecked())

    ui.LocalImage.setEnabled(True)
    ui.OnlineImage.setEnabled(isOpen)

def Local_image():
    global img_waiting_process, isRead, filename
    path, _ = QFileDialog.getOpenFileName(
        None,
        "打开图像文件",
        "",
        "Image Files (*.bmp *.jpg *.png *.jpeg);;All Files (*)"
    )
    if not path:
        return  # 用户取消
    else:
        filename = os.path.basename(path)
        img_waiting_process = cv2.imread(path,cv2.IMREAD_COLOR)
        isRead = True
        enable_controls()
        # show_image(filename,img_waiting_process)
        open_img_window()

def OnlineImage():
    global img_waiting_process, isRead, filename
    img_waiting_process = grab_image()
    isRead = True
    enable_controls()
    open_img_window()
    # show_image("GRAB", img_waiting_process)

def open_img_window():
    # mainWindow.img_window = ImgWindow()
    mainWindow.img_window.show()
    mainWindow.img_window.raise_()
    mainWindow.img_window.setInputImage(img_waiting_process)

def grab_image():
    obj_cam_operation.is_grabbing = True
    while obj_cam_operation.grab_img is None:
        continue
    img_bgr = cv2.cvtColor(obj_cam_operation.grab_img, cv2.COLOR_BAYER_BG2BGR)
    # show_image("bgr",img_bgr)
    return img_bgr

def detect_line():
    global img_waiting_process,filename
    img_after_process = line_process(filename,img_waiting_process)
    mainWindow.img_window.setInputImage(img_waiting_process)
    mainWindow.img_window.setOutputImage(img_after_process)

def detect_hole():
    global img_waiting_process,filename
    img_after_process = hole_process(filename,img_waiting_process)

    mainWindow.img_window.setOutputImage(img_after_process)

def detect_rust():
    global img_waiting_process,filename
    img_after_process = rust_process(filename,img_waiting_process)
    mainWindow.img_window.setInputImage(img_waiting_process)
    mainWindow.img_window.setOutputImage(img_after_process)

def save_param():
    param = {
        "exposure_time": ui.edtExposureTime.text(),
        "gain": ui.edtGain.text(),
        "frame_rate": ui.edtFrameRate.text()
    }
    with open('param.json', 'w', encoding='utf-8') as fp:
        # 把python类型的数据以json格式储存到文件中
        json.dump(param, fp, ensure_ascii=False)
    print("保存成功")

def read_param():
    with open('param.json', 'r', encoding='utf-8') as fp:
        param = json.load(fp)
    ui.edtExposureTime.setText(param["exposure_time"])
    ui.edtGain.setText(param["gain"])
    ui.edtFrameRate.setText(param["frame_rate"])

def LoadModel():
    global cls_model, seg_model
    Cls_Model_Map = {
        "yolov11": "D:\PycharmProjects\segformer\model\yolo\cls\yolov12l_cls_last.pt"
    }

    Seg_Model_Map = {
        "segformer": "D:\PycharmProjects\segformer\model\segformer\iter_8000.pth"
    }
    config = "D:\PycharmProjects\segformer\model\segformer\segformer.b5.640x640.ade.160k.py"
    cls_model_name = mainWindow.img_window.ui.Cls_Models.currentText()
    # if cls_model_name in Cls_Model_Map:
    cls_model_path = Cls_Model_Map[cls_model_name]
    cls_model = load_yolo_model(cls_model_path)
    mainWindow.img_window.ui.Setup.setText(f"已加载模型{cls_model_name}")

    seg_model_name = mainWindow.img_window.ui.Seg_Models.currentText()
    seg_model_path = Seg_Model_Map[seg_model_name]
    seg_model = load_segformer_model(seg_model_path, config)
    mainWindow.img_window.ui.Setup.setText(f"已加载模型{seg_model_name}")

def Predict_Img():
    global img_waiting_process, img_after_process
    cls_id = yolo_cls_binary_infer(cls_model, img_waiting_process)
    if cls_id == 1:
        # gray = cv2.cvtColor(img_waiting_process, cv2.COLOR_BGR2GRAY)
        # gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        _,img_after_process,_ = segformer_infer_single(seg_model, img_waiting_process)
        mainWindow.img_window.setOutputImage(img_after_process)
    else:
        mainWindow.img_window.setOutputImage(img_waiting_process)

def init_mainwindow():
    ui.bnEnum.clicked.connect(enum_devices)
    ui.bnOpen.clicked.connect(open_device)
    ui.bnClose.clicked.connect(close_device)
    ui.bnStart.clicked.connect(start_grabbing)
    ui.bnStop.clicked.connect(stop_grabbing)

    ui.radioTriggerMode.clicked.connect(set_software_trigger_mode)
    ui.radioContinueMode.clicked.connect(set_continue_mode)
    ui.bnSoftwareTrigger.clicked.connect(trigger_once)

    ui.bnGetParam.clicked.connect(get_param)  # 读取参数
    ui.bnSetParam.clicked.connect(set_param)  # 保存参数
    ui.bnSaveImage.clicked.connect(save_bmp)  # 保存BMP格式图片

    ui.OnlineImage.clicked.connect(OnlineImage)
    ui.LocalImage.clicked.connect(Local_image)

    ui.SaveParam.clicked.connect(save_param)
    ui.ReadParam.clicked.connect(read_param)

def init_ImgWindow():
    mainWindow.img_window = ImgWindow()
    mainWindow.img_window.ui.Cls_Models.clear()
    mainWindow.img_window.ui.Cls_Models.addItems(["yolov11"])
    mainWindow.img_window.ui.Seg_Models.addItems(["segformer"])
    mainWindow.img_window.ui.LoadModel.clicked.connect(LoadModel)
    mainWindow.img_window.ui.Predict.clicked.connect(Predict_Img)
    mainWindow.img_window.ui.SaveResult.clicked.connect(Save_Img)
    mainWindow.img_window.ui.LineDetect.clicked.connect(detect_line)
    mainWindow.img_window.ui.HoleDetect.clicked.connect(detect_hole)
    mainWindow.img_window.ui.RustDetect.clicked.connect(detect_rust)

# -----------------------------
# 主程序入口
# -----------------------------
if __name__ == "__main__":
    # 初始化海康 MVS SDK（全局只需一次）
    MvCamera.MV_CC_Initialize()
    # -----------------------------
    # Qt 应用初始化与信号绑定
    # -----------------------------
    app = QApplication(sys.argv)
    mainWindow = MainWindow()
    ui = mainWindow.ui
    ui.setupUi(mainWindow)
    init_mainwindow()
    init_ImgWindow()

    enable_controls()

    mainWindow.show()
    app.exec_()

    # 程序退出前释放资源
    close_device()
    MvCamera.MV_CC_Finalize()
    sys.exit()
