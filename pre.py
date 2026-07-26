from ultralytics import YOLO
from ultralytics import RTDETR
import cv2
import os
from glob import glob

# 加载训练好的模型
model = RTDETR('D:/ultralytics-main/best/best/detrbest.pt')  # 替换为你的模型路径

# 输入和输出文件夹
input_dir = 'D:/ultralytics-main/test/test'     # 存放原图的文件夹
output_dir = 'D:/ultralytics-main/3/detr'   # 存放检测结果的文件夹
os.makedirs(output_dir, exist_ok=True)

# 遍历所有图片
image_paths = glob(os.path.join(input_dir, '*.jpg'))  # 可根据需要替换为png或其他格式

for img_path in image_paths:
    # 使用模型进行推理
    results = model(img_path)

    # 保存结果图像
    img_name = os.path.basename(img_path)
    save_path = os.path.join(output_dir, img_name)
    results[0].save(filename=save_path)

    print(f'Detected and saved: {save_path}')
