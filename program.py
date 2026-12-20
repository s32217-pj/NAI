#https://huggingface.co/Vombit/yolo12x_cs2
from huggingface_hub import hf_hub_download
import numpy as np
from ultralytics import YOLO
from pathlib import Path
from cv2.typing import MatLike
import cv2
import mss

#GLOBAL CONSTANTS

IMAGES_DIR = Path("./data/images")

IMAGES_OUTPUT_DIR = Path("./data/images/output")
IMAGES_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_COLORS = {
    0: (255, 255, 0),  # Counter-terrorist
    1: (255, 0, 0),    # Counter-terrorist head
    2: (0, 255, 255),  # Terrorist
    3: (0, 0, 255)     # Terrorist head
}

#END GLOBAL CONSTANTS

#GLOBAL VARIABLES

#https://huggingface.co/Vombit/yolo12x_cs2
weights = hf_hub_download("Vombit/yolo12x_cs2", "yolo12x_cs2.pt")
model = YOLO(weights)

#Set to the OBS camera ID
screen = cv2.VideoCapture(0)

#END GLOBAL VARIABLES


def process_frame(frame: MatLike) -> MatLike:
    results = model.predict(frame, conf=0.4, imgsz=1280)
    result = results[0]

    for box in result.boxes:

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        conf = float(box.conf[0])
        class_id = int(box.cls[0])
        class_name = result.names[class_id]

        color = CLASS_COLORS[class_id]

        # Cienki bounding box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            1
        )

        label = f"{class_name} {conf:.2f}"

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA
        )

    return frame

def main():

    with mss.mss() as sct:
        monitor = sct.monitors[1]

        while True:

            # ret, frame= screen.read()

            # if not ret:
            #     continue

            # Screenshot
            screenshot = sct.grab(monitor)

            # BGRA -> BGR
            frame = np.asarray(screenshot)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            cv2_frame = process_frame(frame)

            #Show the frame
            cv2.imshow("Example", cv2_frame)

            #Quit on escape
            if cv2.waitKey(1) & 0xFF == 27:
                break

        screen.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
