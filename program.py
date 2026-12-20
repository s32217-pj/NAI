#https://huggingface.co/Vombit/yolo12x_cs2
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from pathlib import Path
import cv2

IMAGES_DIR = Path("./data/images")

IMAGES_OUTPUT_DIR = Path("./data/images/output")
IMAGES_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_COLORS = {
    0: (255, 255, 0),  # Counter-terrorist
    1: (255, 0, 0),    # Counter-terrorist head
    2: (0, 255, 255),  # Terrorist
    3: (0, 0, 255)     # Terrorist head
}

#https://huggingface.co/Vombit/yolo12x_cs2
weights = hf_hub_download("Vombit/yolo12x_cs2", "yolo12x_cs2.pt")
model = YOLO(weights)

for image_file in IMAGES_DIR.glob("*"):
    if image_file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        continue

    results = model.predict(image_file, conf=0.5, imgsz=1280)
    
    result = results[0]
    image = cv2.imread(image_file)

    for box in result.boxes:

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        conf = float(box.conf[0])
        class_id = int(box.cls[0])
        class_name = result.names[class_id]

        color = CLASS_COLORS[class_id]

        # Cienki bounding box
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            1
        )

        label = f"{class_name} {conf:.2f}"

        cv2.putText(
            image,
            label,
            (x1, max(y1 - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA
        )

    cv2.imwrite(
        str(IMAGES_OUTPUT_DIR / image_file.name),
        image
    )
