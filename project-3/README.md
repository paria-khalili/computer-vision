[README.md](https://github.com/user-attachments/files/36925403/README.md)
# Evaluating Pretrained Vision Models: Classification, Detection, and Segmentation

This project compares 14 pretrained deep learning models on four core computer vision tasks. No model was trained or fine-tuned. The goal was to measure how the models behave in practice: how accurate, robust, and fast they are, and where and why they fail.

It was the third mini-project of the *Fundamentals of Computer Vision* course at the University of Tehran (Fall 2026).

## Sections

| Section | Task | Models |
|---|---|---|
| [1](section-1-image-classification) | Image classification | ResNet50, MobileNetV3-Large, ViT-B/16, CLIP ViT-B/32 |
| [2](section-2-object-detection) | Object detection | Faster R-CNN, YOLOv8n, YOLOv8s, DETR |
| [3](section-3-semantic-segmentation) | Semantic segmentation | U-Net, DeepLabV3, SegFormer-B0 |
| [4](section-4-instance-segmentation) | Instance and panoptic segmentation | Mask R-CNN, YOLOv8m-seg, Mask2Former |

Each folder contains the executed notebook, the results as CSV files, and a short README. The full report is available as a [PDF (in Persian)](report.pdf).

## Key Findings

- **Clean accuracy does not show robustness.** All four classifiers were 100% correct on the 12 clean images. After strong downscaling, the 1000-class accuracy of MobileNetV3 fell to 58.3%.
- **Speed and accuracy trade off in detection.** YOLOv8n was about 7 times faster than Faster R-CNN (0.021 s vs. 0.155 s per image), but its mAP was lower (0.285 vs. 0.394).
- **The choice of metric can change the ranking.** In semantic segmentation, U-Net was best when pixels were pooled over all images, while DeepLabV3 was best when IoU was averaged per image.
- **Semantic masks cannot count objects reliably.** In a traffic scene, Mask R-CNN found 11 cars, but the semantic mask had only 3 connected regions.

![Input image, Mask R-CNN, and YOLOv8m-seg results on a traffic scene](section-4-instance-segmentation/figures/instance_comparison.jpg)

## Methods

- **Evaluation:** top-1 and top-5 accuracy, IoU, precision, recall, COCO mAP, and pixel accuracy
- **Robustness:** controlled blur, noise, low light, low contrast, occlusion, low resolution, and JPEG compression
- **Explainability:** Grad-CAM and Attention Rollout
- **Classical methods:** CLAHE, denoising, Watershed, and Gaussian Mixture Models
- **Benchmarking:** inference time, model size, and number of parameters on an NVIDIA Tesla T4 GPU

**Tools:** Python, PyTorch, Torchvision, Hugging Face Transformers, Ultralytics, OpenCLIP, OpenCV, scikit-learn, pycocotools

## Limitations

The test sets are small (6 to 12 images per section), so the results describe these images and are not general rankings of the models.

## Authors and Acknowledgements

This was a two-person project by **Paria Khalili** and **Maryam Zolghadr**. The course provided the starter notebooks and most of the test images. Claude (Anthropic) was used as an AI assistant for coding and for drafting the report.
