import os
from PIL import Image

def convert_images_to_jpg(src_dir):
    for filename in os.listdir(src_dir):
        filepath = os.path.join(src_dir, filename)
        if os.path.isfile(filepath) and not filename.startswith('.'):
            name, ext = os.path.splitext(filename)
            ext = ext.lower()
            # 跳过已经是 jpg 的文件
            if ext in ['.png', '.jpeg', '.bmp', '.tif', '.tiff']:
                try:
                    img = Image.open(filepath).convert('RGB')  # 转为RGB，防止保存时通道问题
                    new_filepath = os.path.join(src_dir, name + '.jpg')
                    img.save(new_filepath, 'JPEG')
                    print(f"Converted: {filename} -> {name}.jpg")
                    # 如果需要删除源文件，取消下一行注释
                    os.remove(filepath)
                except Exception as e:
                    print(f"Failed to convert {filename}: {e}")

if __name__ == '__main__':
    folder_path = "F:/history_runs/segformer/train_data_50/JPEGImages/"  # 修改为你的路径
    convert_images_to_jpg(folder_path)
