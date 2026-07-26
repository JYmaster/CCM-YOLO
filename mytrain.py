import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO
from ultralytics import RTDETR

if __name__ == '__main__':
    model = YOLO('D:/ultralytics-main/ultralytics/cfg/models/v8/yolov8.yaml')
    #model = RTDETR('D:/ultralytics-main/ultralytics/cfg/models/rt-detr/rtdetr-l.yaml')
    model.load('D:/ultralytics-main/yolov8s.pt') # loading pretrain weights
    model.train(data=r'D:/ultralytics-main/ultralytics/cfg/datasets/PV2.yaml',
                cache=False,
                imgsz=640,
                epochs=300,
                single_cls=False,  # 是否是单类别检测
                batch=8,
                close_mosaic=10,
                workers=0,
                device='0',
                optimizer='SGD',  # using SGD
                # resume='', # 如过想续训就设置last.pt的地址
                amp=False,  # 如果出现训练损失为Nan可以关闭amp
                project='runs/trainPV2',
                name='exp',
                patience=300,
                )