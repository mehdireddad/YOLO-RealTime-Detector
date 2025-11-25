from ultralytics import YOLO
import cv2
import math

# 1. Initialize Webcam
# Use 0 for the default webcam. If you have multiple cameras, try 1, 2, etc.
cap = cv2.VideoCapture(0)

# Set resolution (optional, but good for performance)
cap.set(3, 640)  # Width
cap.set(4, 480)  # Height

# 2. Load the YOLOv8 Model
# It automatically downloads the 'yolov8n.pt' weights the first time you run it.
model = YOLO('yolov8n.pt')

# Define the names of the 80 COCO classes the model is trained on
classNames = [
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrotq", "hot dog", "pizza", "donut", "cake", "chair",
    "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]

# Confidence threshold to only show confident detections
CONFIDENCE_THRESHOLD = 0.5

print("Starting Webcam Detection. Press 'q' to quit.")

# 3. Main Real-Time Processing Loop
while True:
    # Read a frame from the webcam
    success, img = cap.read()

    if not success:
        print("Failed to read frame from camera. Exiting.")
        break

    # Run YOLOv8 inference on the frame
    # The 'stream=True' argument makes it use a generator, which is slightly more memory-efficient
    results = model(img, stream=True)

    # Process results (bounding boxes, class names, and confidence)
    for r in results:
        boxes = r.boxes

        for box in boxes:
            # Check confidence score
            confidence = math.ceil((box.conf[0] * 100)) / 100

            if confidence >= CONFIDENCE_THRESHOLD:
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                # Get class name
                cls = int(box.cls[0])
                class_name = classNames[cls]

                # Draw the bounding box (color: Magenta, thickness: 3)
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

                # Display the label and confidence (color: Blue)
                label = f'{class_name} {confidence}'
                font = cv2.FONT_HERSHEY_SIMPLEX
                cv2.putText(img, label, (x1, max(y1 - 10, 20)), font, 0.6, (255, 0, 0), 2)

    # Display the resulting frame
    cv2.imshow('Real-Time YOLOv8 Object Detector', img)

    # 4. Exit Condition (Press 'q')
    if cv2.waitKey(1) == ord('q'):
        break

# 5. Cleanup Resources
cap.release()
cv2.destroyAllWindows()
print("Detection system closed.")