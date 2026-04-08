from ultralytics import YOLO
model = YOLO("C:/big data/CV/yolo26n-pose.pt")

model.predict(
    source=0,            # 摄像头
    show=True,           # 实时显示画面
    save=True,           # 自动保存结果视频
    conf=0.3,            # 置信度
    imgsz=640            # 画面尺寸
)

print(" 摄像头姿态检测运行中！")
print(" 视频保存在 runs/pose/predictq/ 文件夹里")
