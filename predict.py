from ultralytics import YOLO

model = YOLO("best.pt")

model.predict(
    source="video2.mp4",
    conf=0.3,
    save=True,
    show=False   
)