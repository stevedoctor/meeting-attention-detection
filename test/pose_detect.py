from ultralytics import YOLO

model = YOLO("C:/big data/CV/yolo26n-pose.pt")

# 测试图片
image_path = "https://ultralytics.com/images/bus.jpg"

# 运行姿态检测
results = model.predict(source=image_path, save=True)

print(" 姿态检测成功！")
print(" 结果在 runs/pose/predict/ 里面")