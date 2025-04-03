import torch
import torch.nn as nn
import torch.nn.functional as F
import supervision as sv
import cv2
import numpy as np

from rfdetr import RFDETRBase
from ultralytics import RTDETR
from rfdetr.util.coco_classes import COCO_CLASSES
from PIL import Image

# Load image
#image_path = "/home/bruno/Workspace/Master/MscDissertation/Architectures/models/samples/cars.jpg"
image_path = "/home/bruno/Workspace/Master/MscDissertation/Architectures/outf/rv_single_agent/dataloader_train/range/scene_764.png"
image = Image.open(image_path)

# Set up visualization parameters
color = sv.ColorPalette.from_hex([
    "#ffff00", "#ff9b00", "#ff8080", "#ff66b2", "#ff66ff", "#b266ff",
    "#9999ff", "#3399ff", "#66ffff", "#33ff99", "#66ff66", "#99ff00"
])
text_scale = sv.calculate_optimal_text_scale(resolution_wh=image.size)
thickness = sv.calculate_optimal_line_thickness(resolution_wh=image.size)

bbox_annotator = sv.BoxAnnotator(color=color, thickness=thickness)
label_annotator = sv.LabelAnnotator(
    color=color,
    text_color=sv.Color.BLACK,
    text_scale=text_scale,
    smart_position=True
)

# ---------- RFDETR Model ----------
model_rfdetr = RFDETRBase()
detections_rfdetr = model_rfdetr.predict(image, threshold=0.2)
print("RFDETR Detections:", detections_rfdetr)

# Create labels for RFDETR detections
labels_rfdetr = [
    f"{COCO_CLASSES[class_id]} {confidence:.2f}"
    for class_id, confidence
    in zip(detections_rfdetr.class_id, detections_rfdetr.confidence)
]

# Annotate and save RFDETR image
annotated_image_rfdetr = image.copy()
annotated_image_rfdetr = bbox_annotator.annotate(annotated_image_rfdetr, detections_rfdetr)
annotated_image_rfdetr = label_annotator.annotate(annotated_image_rfdetr, detections_rfdetr, labels_rfdetr)
annotated_image_rfdetr.save("samples/Detection_rfdetr.png")

# ---------- RTDETR Model ----------
model_rtdetr = RTDETR("rtdetr-x.pt")  # Load the pre-trained RTDETR model
results = model_rtdetr(image_path)

# Convert RTDETR results to supervision Detections format
result = results[0]
boxes = result.boxes.xyxy.cpu().numpy()  # Get bounding boxes in [x1, y1, x2, y2] format
confidence = result.boxes.conf.cpu().numpy()
class_ids = result.boxes.cls.cpu().numpy().astype(int)

# Create supervision Detections object
detections_rtdetr = sv.Detections(
    xyxy=boxes,
    confidence=confidence,
    class_id=class_ids
)
print("RTDETR Detections:", detections_rtdetr)

# Create labels for RTDETR detections using the model's class names
labels_rtdetr = [
    f"{result.names[class_id]} {conf:.2f}"
    for class_id, conf
    in zip(detections_rtdetr.class_id, detections_rtdetr.confidence)
]

# Annotate and save RTDETR image
annotated_image_rtdetr = image.copy()
annotated_image_rtdetr = bbox_annotator.annotate(annotated_image_rtdetr, detections_rtdetr)
annotated_image_rtdetr = label_annotator.annotate(annotated_image_rtdetr, detections_rtdetr, labels_rtdetr)
annotated_image_rtdetr.save("samples/Detection_rtdetr.png")

# Create a side-by-side comparison (optional)
width, height = image.size
comparison = Image.new('RGB', (width * 2, height))
comparison.paste(annotated_image_rfdetr, (0, 0))
comparison.paste(annotated_image_rtdetr, (width, 0))
comparison.save("samples/Detection_comparison.png")

print("All detections saved successfully!")
