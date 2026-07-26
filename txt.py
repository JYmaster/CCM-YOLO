import os
import cv2
from glob import glob

# 类别名映射：根据你的类别来修改
names = ['broken', 'hot_spot', 'black_border', 'scratch', 'no_electricity']  # 可修改为你的类别列表

# 文件夹路径
image_dir = 'D:/ultralytics-main/test/test/'
label_dir = 'D:/ultralytics-main/test/label/'
output_dir = 'D:/ultralytics-main/3/label'
os.makedirs(output_dir, exist_ok=True)

# 获取所有图片路径
image_paths = glob(os.path.join(image_dir, '*.jpg'))  # 支持 .jpg，可扩展为 png 等

for img_path in image_paths:
    # 获取文件名（不含扩展名）
    filename = os.path.splitext(os.path.basename(img_path))[0]
    txt_path = os.path.join(label_dir, f'{filename}.txt')

    # 如果标签不存在，跳过
    if not os.path.exists(txt_path):
        print(f'[跳过] 标签文件不存在: {txt_path}')
        continue

    # 读取图像
    img = cv2.imread(img_path)
    h, w, _ = img.shape

    # 读取标签
    with open(txt_path, 'r') as f:
        lines = f.readlines()

    # 画每个框
    for line in lines:
        parts = line.strip().split()
        class_id = int(parts[0])
        x_center, y_center, box_w, box_h = map(float, parts[1:])

        # 转换为绝对坐标
        x_center *= w
        y_center *= h
        box_w *= w
        box_h *= h

        x1 = int(x_center - box_w / 2)
        y1 = int(y_center - box_h / 2)
        x2 = int(x_center + box_w / 2)
        y2 = int(y_center + box_h / 2)

        # 绘制框和标签
        label = f'{names[class_id]}'
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # 保存图像
    save_path = os.path.join(output_dir, f'{filename}.jpg')
    cv2.imwrite(save_path, img)
    print(f'[已保存] {save_path}')
