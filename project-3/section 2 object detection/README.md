# Section 2: Object Detection

This section compares three families of object detectors: two-stage, one-stage, and transformer-based.

**Models:** Faster R-CNN (ResNet50-FPN v2), YOLOv8n, and DETR (ResNet50), all with COCO weights. YOLOv8s was added as an extra comparison.

**Data:** 8 images from COCO val2017 with 112 labelled objects in 26 classes

## What Was Done

- Ran the three detectors and mapped their outputs to one common label format
- Implemented IoU, greedy matching of predictions to ground truth, precision, and recall
- Computed mAP with the official COCO evaluation tool (pycocotools)
- Studied the effect of the confidence threshold (0.25, 0.50, 0.75)
- Analysed errors on two difficult images: a crowded scene and a scene with very small objects

## Results

| Metric | Faster R-CNN | YOLOv8n | DETR |
|---|---|---|---|
| mAP@0.50:0.95 | **0.394** | 0.285 | **0.394** |
| AP@0.50 | **0.628** | 0.485 | 0.627 |
| AP (small objects) | **0.280** | 0.066 | 0.163 |
| AP (large objects) | 0.639 | 0.577 | **0.744** |
| Precision / recall at 0.5 confidence | 0.594 / 0.679 | 0.903 / 0.250 | 0.408 / 0.634 |
| Time per image (s, Tesla T4) | 0.155 | **0.021** | 0.124 |
| Parameters (M) | 43.7 | **3.2** | 41.5 |

![Detections of the three models on the two difficult images](figures/hard_images.jpg)

## Main Observations

- Faster R-CNN and DETR had the same mAP, but different strengths: Faster R-CNN was better on small objects and DETR on large ones.
- YOLOv8n was the fastest model. Its detections were usually correct, but it missed many objects.
- The same confidence threshold does not mean the same thing for different models, so it should be chosen for each model separately.
- Small objects were the main weakness of all three models.
